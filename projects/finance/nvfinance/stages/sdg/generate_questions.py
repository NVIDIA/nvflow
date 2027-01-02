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
"""Generate questions for financial reasoning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nvfinance.stages.shared.gym_generation import check_rollout_config, plan_generation
from nvflow.execution import PlannedExecutionStage
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

# Run with uv run nvflow run generate_questions --config=projects/finance/workflows/sdg/template-based-sdg.yaml --cluster my_cluster


class GenerateQuestionsStage(PlannedExecutionStage):
    """Generate questions for financial reasoning."""

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import (
            StagePlan,
            declare_task_outputs,
            internalize_dependencies,
            plan_run_cmd,
            rekey_tasks,
        )

        config = context.config
        input_file = str(config["input_file"])
        output_file = str(config["output_file"])
        sampling_mode = config.get("sampling_mode", "exhaustive")

        output_dir = Path(output_file).parent
        prepped_file = str(output_dir / (Path(input_file).stem + "_prepped.jsonl"))
        generation_folder = output_dir / Path(input_file).stem

        prep_kwargs: dict[str, Any] = {
            "input_file": input_file,
            "company_info_file": config["company_info_file"],
            "start_year": config["start_year"],
            "end_year": config["end_year"],
            "mode": sampling_mode,
            "output_file": prepped_file,
        }
        if sampling_mode == "sample":
            prep_kwargs.update(
                total_samples=config["total_samples"], seed=config.get("sampling_seed", 42)
            )
            if config.get("form_weights"):
                prep_kwargs["form_weights"] = json.dumps(dict(config["form_weights"]))

        # Generate or sample the company/year combinations the questions ask about.
        prep_expname = f"{context.expname}-prep"
        with declare_task_outputs(output_file=prepped_file):
            prep = plan_run_cmd(
                context,
                build_python_cmd("nvfinance.utils.sdg.prepare_question_gen_data", **prep_kwargs),
                cluster=context.target.cluster,
                log_dir=str(generation_folder / "prep-logs"),
                expname=prep_expname,
                run_after=list(context.run_after) or None,
            )

        postprocess_cmd = (
            f"python3 -m nvfinance.utils.sdg.parse_generated_questions "
            f"--input_file {generation_folder / 'output.jsonl'} --output_file {output_file}"
        )
        generation = plan_generation(
            context,
            expname=context.expname,
            label="questions",
            input_file=prepped_file,
            output_dir=str(generation_folder),
            prompt_config=config["prompt_config"],
            rollout=config["rollout"],
            run_after=[prep_expname],
            postprocess_cmd=postprocess_cmd,
            output_file=output_file,
        )
        tasks = (
            *rekey_tasks(prep.tasks, stage=context.stage, prefix=f"{context.stage}.prep"),
            *generation,
        )
        return StagePlan(stage=context.stage, tasks=internalize_dependencies(tasks))

    def validate_config(self, config: dict[str, Any]) -> None:
        check_rollout_config(config, "generate_questions")
        mode = config.get("sampling_mode", "exhaustive")
        if mode not in {"exhaustive", "sample"}:
            raise ValueError("'sampling_mode' must be either 'exhaustive' or 'sample'")
        if mode == "sample" and int(config.get("total_samples", 0)) <= 0:
            raise ValueError("'total_samples' must be positive in sample mode")
