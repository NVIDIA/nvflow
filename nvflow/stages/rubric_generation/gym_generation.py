# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Plan one rubric model step on NeMo Gym.

A step renders its prompt over its input rows, collects one reply per row from
``rollout.models.policy`` on Gym's format_verification environment, and runs
the step's parser on the replies, which Gym's enrich step joins back to their
rows under ``generation``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout
from nvflow.integrations.nemo_gym.operation_config import parse_model_endpoint

from .contracts import GENERATION_KEY

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

CONTRACT_VERSION = 1
FORMAT_VERIFICATION_CONFIG = (
    "{{NVFLOW_CODE_ROOT}}/nvflow/integrations/nemo_gym/configs/format_verification.yaml"
)
FORMAT_VERIFICATION_AGENT = "sdg_format_verification_simple_agent"
ROLLOUT_KEYS = frozenset(
    {"models", "num_chunks", "num_samples_in_parallel", "dependent_jobs", "responses_create_params"}
)
# The rollout's counts, each with the least it may be.
_COUNTS = {"num_chunks": 1, "num_samples_in_parallel": 1, "dependent_jobs": 0}
# NeMo-Skills settings from before the model steps ran on NeMo Gym.
LEGACY_KEYS = (
    "stage_kwargs",
    "ranking_stage_kwargs",
    "generation_stage_kwargs",
    "inline_args",
    "ranking_inline_args",
    "generation_inline_args",
    "generation_key",
)


def require_contract(config: Mapping[str, Any], stage: str) -> None:
    """Fail on another contract version or on NeMo-Skills settings, naming their Gym ones."""
    version = config.get("contract_version")
    if version is not None and version != CONTRACT_VERSION:
        raise ValueError(f"{stage} supports contract_version {CONTRACT_VERSION}, got {version!r}")
    legacy = [key for key in LEGACY_KEYS if key in config]
    if legacy:
        raise ValueError(
            f"{stage} serves its model through NeMo Gym (found {', '.join(legacy)}): set "
            "rollout.models.policy and rollout.num_chunks instead of stage_kwargs, and "
            "rollout.responses_create_params (max_output_tokens for tokens_to_generate) and "
            "rollout.num_samples_in_parallel instead of ++inference and ++max_concurrent_requests, "
            f"and drop generation_key: Gym puts every reply under {GENERATION_KEY}"
        )


def require_rollout(rollout: Any, stage: str) -> None:
    """Validate the rollout settings a model step runs with: one policy model and Gym's keys."""
    if not isinstance(rollout, Mapping):
        raise ValueError(f"{stage} requires a 'rollout' mapping with models.policy")
    unknown = sorted(set(rollout) - ROLLOUT_KEYS)
    if unknown:
        raise ValueError(f"{stage} rollout has unknown key(s): {', '.join(unknown)}")
    for key, least in _COUNTS.items():
        value = rollout.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < least
        ):
            raise ValueError(f"{stage} rollout.{key} must be an integer of at least {least}")
    if not isinstance(rollout.get("responses_create_params") or {}, Mapping):
        raise ValueError(f"{stage} rollout.responses_create_params must be a mapping")
    models = rollout.get("models")
    if not isinstance(models, Mapping) or "policy" not in models:
        raise ValueError(f"{stage} requires rollout.models.policy")
    if len(models) > 1:
        others = ", ".join(sorted(set(models) - {"policy"}))
        raise ValueError(
            f"{stage} serves one model: rollout.models takes policy only, not {others}"
        )
    try:
        parse_model_endpoint("policy", models["policy"])
    except ValueError as error:
        raise ValueError(f"{stage}: {error}") from error


def replies_file(generation_dir: str) -> str:
    """Return the step's replies, each joined to its row under ``generation``."""
    return NativeGymOutputLayout.collection(generation_dir).analyzed_artifacts.rollouts.as_posix()


def plan_model_step(
    context: PlanningContext,
    *,
    input_file: str,
    generation_dir: str,
    prompt: str,
    rollout: Mapping[str, Any],
    defaults: Mapping[str, Any],
    reply_key: str,
    parse_command: str,
    output_file: str,
) -> StagePlan:
    """Plan the step's Gym generation, then its parser, which writes ``output_file``."""
    from nvflow.execution import (
        StagePlan,
        declare_task_outputs,
        internalize_dependencies,
        plan_run_cmd,
        rekey_tasks,
    )
    from nvflow.integrations.nemo_gym.generation import plan_gym_generation

    config = context.config
    container = str(config.get("container") or "nemo-gym")
    installation_command = config.get("installation_command")
    generation_expname = f"{context.expname}-gym"
    generation = plan_gym_generation(
        context,
        task_index=0,
        cluster=context.target.cluster,
        rollout_expname=generation_expname,
        run_after=list(context.run_after) or None,
        input_file=input_file,
        output_dir=generation_dir,
        prompt_template=prompt,
        gym_config_paths=[FORMAT_VERIFICATION_CONFIG],
        gym_agent_name=FORMAT_VERIFICATION_AGENT,
        container=container,
        render_container=container,
        vllm_container=config.get("vllm_container"),
        installation_command=installation_command,
        # A null setting is unset, so Gym's default applies.
        rollout={
            **{key: value for key, value in rollout.items() if value is not None},
            "responses_create_params": {
                **defaults,
                **dict(rollout.get("responses_create_params") or {}),
            },
        },
        # Gym joins each reply to its row by the prompt, so two rows with one
        # prompt would leave one without a reply.
        fail_on_duplicate_prompts=True,
        # Gym's reward only marks the replies that hold the step's JSON key; the
        # parser decides which replies are usable.
        extra_record_fields={
            "verifier": {
                "type": "regex",
                "verify_regex": [f'"{reply_key}"'],
                "verify_min_matches": 1,
            }
        },
    )
    generation_tasks = rekey_tasks(
        generation.tasks, stage=context.stage, prefix=f"{context.stage}.gym"
    )
    with declare_task_outputs(output_file=output_file):
        parse = plan_run_cmd(
            context,
            parse_command,
            cluster=context.target.cluster,
            container=container,
            installation_command=installation_command,
            log_dir=f"{generation_dir}/parse-logs",
            expname=context.expname,
            run_after=[generation_expname] if generation_tasks else list(context.run_after) or None,
        )
    parse_tasks = rekey_tasks(parse.tasks, stage=context.stage, prefix=f"{context.stage}.parse")
    return StagePlan(
        stage=context.stage,
        tasks=internalize_dependencies((*generation_tasks, *parse_tasks)),
    )
