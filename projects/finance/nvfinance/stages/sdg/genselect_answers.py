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
"""GenSelect: run multiple rollout seeds through an LLM judge to pick the best answer.

Pipeline position: after rollout generation, before filter_answers/SFT data prep.

The stage has two sub-steps:
  1. prepare_genselect_data  — merges per-seed rollout files into one JSONL of
                               (problem, solutions, reasonings) records.
  2. LLM judge (vLLM/SGLang) — reads the prepared JSONL, scores each solution,
                               and writes a selected_answers JSONL.
  3. postprocess_genselect   — extracts the numeric judgment index and maps it
                               back to the winning generation/reasoning.

Rollout inputs (one of, mutually exclusive):
  input_dir   — single directory globbed for output-rs*.jsonl. Baseline
                single-run behaviour (one model's N seeds in one dir).
  input_files — explicit ordered list of rollout JSONLs. Use for multi-model
                rollouts (e.g. 4 DeepSeek seeds + 4 Qwen seeds) or files not
                co-located in one dir. List order = seed index. No manual
                symlinking; prepare_genselect_data merges them per problem.
                Example YAML usage:
                  input_files:
                    - /workspace/.../deepseekv4-.../rollout/output-rs0.jsonl  # seed 0
                    - ...                                                     # seeds 1-3 (DSV4)
                    - /workspace/.../qwen3plus-.../rollout/output-rs0.jsonl   # seed 4
                    - ...                                                     # seeds 5-7 (Qwen)

Key config options:
  prompt_config   — path to the GenSelect judge prompt YAML.
                    Use genselect_answers_no_context.yaml for Q+A-only runs
                    (tool-calling pipeline where context is not available).
  preprocess_args — extra CLI flags forwarded to prepare_genselect_data.
                    Controls what the judge sees without touching stage code:
                      --strip_context       remove context from all records
                                            (required for tool-calling pipeline)
                      --shuffle_solutions   randomise solution order per problem
                                            to eliminate LLM position bias
                    Example YAML usage:
                      preprocess_args: "--strip_context --shuffle_solutions"
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nvfinance.stages.shared.gym_generation import check_rollout_config, plan_generation
from nvflow.execution import PlannedExecutionStage

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

# Run with uv run nvflow run genselect_answers --config=projects/finance/workflows/sdg/template-based-sdg.yaml --cluster my_cluster


class GenselectAnswersStage(PlannedExecutionStage):
    """Generate and select best answers using parallel thinking."""

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import (
            StagePlan,
            declare_task_outputs,
            internalize_dependencies,
            plan_run_cmd,
            rekey_tasks,
        )

        config = context.config
        # Rollout inputs, two mutually exclusive ways:
        #   input_files: explicit ordered list of rollout JSONLs (multi-model:
        #                4 DeepSeek + 4 Qwen, etc.; order = seed index).
        #   input_dir:   single directory globbed for output-rs*.jsonl (baseline
        #                single-run behaviour).
        input_files = config.get("input_files")
        if input_files:
            input_arg = "--input_files " + " ".join(input_files)
        else:
            input_arg = f"--input_dir={config['input_dir']}"
        output_file = str(config["output_file"])
        preprocess_args = config.get("preprocess_args", "")

        output_dir = output_file.removesuffix(".jsonl")
        prepped_file = output_dir + "_prepped.jsonl"
        prep_expname = f"{context.expname}-prep"
        with declare_task_outputs(output_file=prepped_file):
            prep = plan_run_cmd(
                context,
                f"python3 -m nvfinance.utils.sdg.prepare_genselect_data {input_arg} "
                f"--output_file={prepped_file} {preprocess_args}",
                cluster=context.target.cluster,
                log_dir=f"{output_dir}/prep-data-logs",
                expname=prep_expname,
                run_after=list(context.run_after) or None,
            )

        generation = plan_generation(
            context,
            expname=context.expname,
            label="genselect",
            input_file=prepped_file,
            output_dir=output_dir,
            prompt_config=config["prompt_config"],
            rollout=config["rollout"],
            run_after=[prep_expname],
            postprocess_cmd=(
                f"python3 -m nvfinance.utils.sdg.postprocess_genselect "
                f"--input_dir={output_dir} --output_file={output_file}"
            ),
            output_file=output_file,
        )
        tasks = (
            *rekey_tasks(prep.tasks, stage=context.stage, prefix=f"{context.stage}.prep"),
            *generation,
        )
        return StagePlan(stage=context.stage, tasks=internalize_dependencies(tasks))

    def validate_config(self, config: dict[str, Any]) -> None:
        check_rollout_config(config, "genselect_answers")
        if not config.get("input_files") and not config.get("input_dir"):
            raise ValueError("genselect_answers requires either 'input_files' or 'input_dir'")
