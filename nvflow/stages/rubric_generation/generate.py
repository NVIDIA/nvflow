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

"""Shared model-generation stage for all supported rubric methods."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from nvflow.execution import PlannedExecutionStage
from nvflow.execution.commands import build_python_cmd

from .contracts import METHODS
from .gym_generation import (
    plan_model_step,
    replies_file,
    require_contract,
    require_rollout,
)

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

_CONTAINER_PROMPT_ROOT = Path("/nemo_run/code/nvflow/stages/rubric_generation/prompts")
RUBRIC_DEFAULTS = {"temperature": 0.0, "max_output_tokens": 2048}


def default_rubric_prompt(method: str) -> str:
    filename = "simple.yaml" if method == "simple" else "openrubric_contrastive.yaml"
    return str(Path(__file__).with_name("prompts") / filename)


def runtime_rubric_prompt(method: str) -> str:
    """Return the prompt path inside the packaged worker code."""

    filename = "simple.yaml" if method == "simple" else "openrubric_contrastive.yaml"
    return str(_CONTAINER_PROMPT_ROOT / filename)


def rubric_generation_dir(config: dict[str, Any]) -> str:
    return str(config.get("generation_dir") or f"{config['output_file']}.generation")


def build_rubric_postprocess_command(config: dict[str, Any]) -> str:
    prompt = config.get("prompt_config") or runtime_rubric_prompt(config["method"])
    policy = ((config.get("rollout") or {}).get("models") or {}).get("policy") or {}
    return build_python_cmd(
        "nvflow.stages.rubric_generation.postprocess_rubrics",
        input_file=replies_file(rubric_generation_dir(config)),
        output_file=config["output_file"],
        method=config["method"],
        prompt_id=str(prompt),
        model_id=str(policy.get("model", "unknown")),
    )


class GenerateRubricsStage(PlannedExecutionStage):
    """Generate and structurally validate one portable rubric per input record."""

    def validate_config(self, config: dict[str, Any]) -> None:
        require_contract(config, "rubric.generate")
        for field in ("input_file", "output_file", "method"):
            if not config.get(field):
                raise ValueError(f"'{field}' is required for rubric generation")
        if config["method"] not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")
        require_rollout(config.get("rollout"), "rubric.generate")

    def plan(self, context: PlanningContext) -> StagePlan:
        config = dict(context.config)
        return plan_model_step(
            context,
            input_file=config["input_file"],
            generation_dir=rubric_generation_dir(config),
            prompt=str(config.get("prompt_config") or runtime_rubric_prompt(config["method"])),
            rollout=config["rollout"],
            defaults=RUBRIC_DEFAULTS,
            reply_key="rubric",
            parse_command=build_rubric_postprocess_command(config),
            output_file=config["output_file"],
        )
