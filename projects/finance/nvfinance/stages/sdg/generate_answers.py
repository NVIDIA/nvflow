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
"""Generate answers for financial reasoning."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nvfinance.stages.shared.gym_generation import check_rollout_config, plan_generation
from nvflow.execution import PlannedExecutionStage

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

# Run with uv run nvflow run generate_answers --config=projects/finance/workflows/sdg/template-based-sdg.yaml --cluster my_cluster


class GenerateAnswersStage(PlannedExecutionStage):
    """Generate the rollout's ``num_repeats`` answers per question into ``output-rs{i}.jsonl``."""

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import StagePlan, internalize_dependencies

        config = context.config
        tasks = plan_generation(
            context,
            expname=context.expname,
            label="answers",
            input_file=config["input_file"],
            output_dir=config["output_dir"],
            prompt_config=config["prompt_config"],
            rollout=config["rollout"],
            run_after=list(context.run_after) or None,
            # Answer selection reads output-rs*.jsonl, so one answer is numbered too.
            numbered_files=True,
        )
        return StagePlan(stage=context.stage, tasks=internalize_dependencies(tasks))

    def validate_config(self, config: dict[str, Any]) -> None:
        check_rollout_config(config, "generate_answers")
