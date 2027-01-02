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
"""Filter answers based on answerability assessment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nvfinance.stages.shared.gym_generation import check_rollout_config, plan_generation
from nvflow.execution import PlannedExecutionStage

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

# Run with uv run nvflow run filter_answers --config=projects/finance/workflows/sdg/template-based-sdg.yaml --cluster my_cluster


class FilterAnswersStage(PlannedExecutionStage):
    """Filter answers based on answerability assessment.

    An LLM tags each answer ANSWERABLE or UNANSWERABLE under
    ``filter_generation``; the tags are parsed and only ANSWERABLE entries are
    written to ``output_file``.
    """

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import StagePlan, internalize_dependencies

        config = context.config
        output_file = str(config["output_file"])
        generation_folder = output_file.removesuffix(".jsonl")
        parsed_file = f"{generation_folder}/parsed.jsonl"
        postprocess_cmd = (
            f"python3 -m nvfinance.utils.sdg.parse_filter_responses "
            f"--input_file {generation_folder}/output.jsonl --output_file {parsed_file} && "
            f"python3 -m nvfinance.utils.sdg.apply_answer_filter "
            f"--input_file {parsed_file} --output_file {output_file} --keep_tag ANSWERABLE"
        )
        tasks = plan_generation(
            context,
            expname=context.expname,
            label="filter",
            input_file=config["input_file"],
            output_dir=generation_folder,
            prompt_config=config["prompt_config"],
            rollout=config["rollout"],
            run_after=list(context.run_after) or None,
            generation_key="filter_generation",
            postprocess_cmd=postprocess_cmd,
            output_file=output_file,
        )
        return StagePlan(stage=context.stage, tasks=internalize_dependencies(tasks))

    def validate_config(self, config: dict[str, Any]) -> None:
        check_rollout_config(config, "filter_answers")
