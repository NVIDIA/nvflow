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
"""Minimal inspectable generation stage used by the project starter."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from nvflow.core import BaseStage

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StageExecution

# Gym's format_verification environment rewards each reply by its row's
# verifier; this one accepts any reply, so every row keeps what the model wrote.
ACCEPT_ANY_REPLY = {"type": "regex", "verify_regex": [".*"], "verify_min_matches": 0}


class GenerateAnswerStage(BaseStage):
    """Generate one answer per input row with NeMo Gym."""

    def validate_config(self, config: dict[str, Any]) -> None:
        for field in ("input_file", "output_dir", "prompt_config", "rollout"):
            if field not in config:
                raise ValueError(f"Missing required field: {field}")
        input_file = Path(config["input_file"])
        if not input_file.exists() and not input_file.is_absolute():
            raise ValueError(f"Input file does not exist: {input_file}")

    def execution(self, context: PlanningContext) -> StageExecution:
        """Build one exact backend-neutral generation graph."""
        from nvflow.execution import StageExecution
        from nvflow.integrations.nemo_gym.generation import (
            FORMAT_VERIFICATION_AGENT,
            FORMAT_VERIFICATION_CONFIG,
            plan_gym_generation,
        )

        config = dict(context.config)
        return StageExecution.from_plan(
            plan_gym_generation(
                context,
                task_index=0,
                cluster=context.target.cluster,
                rollout_expname=context.expname,
                run_after=list(context.run_after) or None,
                input_file=config["input_file"],
                output_dir=config["output_dir"],
                prompt_template=config["prompt_config"],
                gym_config_paths=[FORMAT_VERIFICATION_CONFIG],
                gym_agent_name=FORMAT_VERIFICATION_AGENT,
                container="nemo-gym",
                render_container="nemo-gym",
                vllm_container="vllm",
                extra_record_fields={"verifier": ACCEPT_ANY_REPLY},
                # Gym joins each reply to its row by the prompt, so rows that render
                # the same prompt would lose replies; stop the render instead.
                fail_on_duplicate_prompts=True,
                # Render on every run: a render left by a run whose GPU job failed
                # would otherwise be reused after the input or prompt changed.
                force_render=True,
                rollout=config["rollout"],
            )
        )
