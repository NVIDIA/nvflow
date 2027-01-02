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
"""Plan a finance generation step on NeMo Gym that writes NeMo-Skills' output files.

A step's ``rollout`` block describes its model as ``nemo_gym.collect`` takes it.
A null drops a setting the workflow inherits; where NeMo-Skills had a default
for that setting, the default applies instead. Gym generates once per distinct
prompt, and rows that render the same prompt share its reply.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, TaskPlan

# Gym's format_verification environment rewards each reply by its row's
# verifier; this one accepts any reply, so every row keeps what the model wrote.
ACCEPT_ANY_REPLY = {"type": "regex", "verify_regex": [".*"], "verify_min_matches": 0}

# NeMo-Skills sent every sampling setting, so a model's own generation defaults
# never applied, and 512 requests at once; Gym sends only the settings given.
NEMO_SKILLS_SAMPLING = {"temperature": 0.0, "top_p": 0.95}
NEMO_SKILLS_EXTRA_BODY = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
NEMO_SKILLS_CONCURRENCY = 512

_NEMO_SKILLS_SETTINGS = ("stage_kwargs", "inline_args")


def check_rollout_config(config: Mapping[str, Any], stage: str) -> None:
    """Require a ``rollout`` block and reject the NeMo-Skills settings it replaced."""
    for key in _NEMO_SKILLS_SETTINGS:
        if key in config:
            raise ValueError(
                f"stages.{stage}.{key} configured NeMo-Skills, which finance no longer uses; "
                "describe the model in a rollout block instead"
            )
    rollout = config.get("rollout")
    if not isinstance(rollout, Mapping):
        raise ValueError(f"stages.{stage}.rollout is required: it describes the model to run")
    if rollout.get("max_num_samples") is not None:
        raise ValueError(
            f"stages.{stage}.rollout.max_num_samples is unsupported: every row needs a reply"
        )
    models = rollout.get("models")
    if not isinstance(models, Mapping) or not isinstance(models.get("policy"), Mapping):
        raise ValueError(
            f"stages.{stage}.rollout.models.policy is required: it is the model that replies"
        )


def _without_nulls(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    return value


def with_nemo_skills_defaults(rollout: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``rollout`` without its null settings, with NeMo-Skills' sampling and
    concurrency where it sets none."""
    block = _without_nulls(rollout)
    block.setdefault("num_samples_in_parallel", NEMO_SKILLS_CONCURRENCY)
    block["responses_create_params"] = {
        **NEMO_SKILLS_SAMPLING,
        **block.get("responses_create_params", {}),
    }
    gym_model = block["models"]["policy"].setdefault("gym_model", {})
    gym_model["extra_body"] = {**NEMO_SKILLS_EXTRA_BODY, **gym_model.get("extra_body", {})}
    return block


def plan_generation(
    context: PlanningContext,
    *,
    expname: str,
    label: str,
    input_file: str,
    output_dir: str,
    prompt_config: str,
    rollout: Mapping[str, Any],
    run_after: list[str] | None,
    generation_key: str = "generation",
    postprocess_cmd: str | None = None,
    output_file: str | None = None,
    numbered_files: bool = False,
) -> tuple[TaskPlan, ...]:
    """Plan replies to ``input_file``'s rows, written to ``output_dir``.

    The replies land in ``output.jsonl``, or in ``output-rs{i}.jsonl`` for each
    of the rollout's repeats, or with ``numbered_files`` even for one repeat,
    from a CPU job named ``expname`` that then runs ``postprocess_cmd``.
    ``label`` keeps the step's task IDs apart from the stage's other tasks.
    """
    from nvflow.execution import declare_task_outputs, plan_run_cmd, rekey_tasks
    from nvflow.execution.commands import build_python_cmd
    from nvflow.integrations.nemo_gym.generation import (
        FORMAT_VERIFICATION_AGENT,
        FORMAT_VERIFICATION_CONFIG,
        plan_gym_generation,
    )
    from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout

    block = with_nemo_skills_defaults(rollout)
    gym_dir = f"{output_dir}/gym"
    gym_expname = f"{expname}-gym"
    generation = plan_gym_generation(
        context,
        task_index=0,
        cluster=context.target.cluster,
        rollout_expname=gym_expname,
        run_after=run_after,
        input_file=input_file,
        output_dir=gym_dir,
        prompt_template=prompt_config,
        gym_config_paths=[FORMAT_VERIFICATION_CONFIG],
        gym_agent_name=FORMAT_VERIFICATION_AGENT,
        container="nemo-gym",
        render_container="nemo-gym",
        vllm_container="vllm",
        extra_record_fields={"verifier": ACCEPT_ANY_REPLY},
        # Render on every run: a render left by a run whose GPU job failed
        # would otherwise be reused after the input or prompt changed.
        force_render=True,
        # The replies job joins each reply to its row itself.
        enrich_module=None,
        rollout=block,
    )
    command = build_python_cmd(
        "nvfinance.utils.shared.gym_replies",
        input_file=input_file,
        prompt_config=prompt_config,
        rollouts=NativeGymOutputLayout.collection(gym_dir).analyzed_artifacts.rollouts.as_posix(),
        output_dir=output_dir,
        generation_key=generation_key,
        num_repeats=int(block.get("num_repeats") or 1),
    )
    if numbered_files:
        command = f"{command} --numbered"
    if postprocess_cmd:
        command = f"{command} && {postprocess_cmd}"
    with declare_task_outputs(output_dir=output_dir, output_file=output_file):
        replies = plan_run_cmd(
            context,
            command,
            cluster=context.target.cluster,
            log_dir=f"{output_dir}/generation-logs",
            expname=expname,
            run_after=[gym_expname],
        )
    return (
        *rekey_tasks(generation.tasks, stage=context.stage, prefix=f"{context.stage}.{label}.gym"),
        *rekey_tasks(replies.tasks, stage=context.stage, prefix=f"{context.stage}.{label}.replies"),
    )
