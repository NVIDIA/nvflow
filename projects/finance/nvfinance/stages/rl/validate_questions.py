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
"""Validate SDG questions before they enter the GRPO pipeline.

Two-phase per-environment pipeline:

1. **Regex prefilter (CPU).** Drops questions that use "the company"/
   "the firm"/etc. with no named company or ticker anywhere in the text.
   Intentionally narrow -- recall over precision.

2. **LLM classifier (GPU).** For every question that survived Phase 1,
   asks a judge model (GPT-OSS-120B by default) to return
   ``Answer: VALID`` / ``Answer: INVALID``.  A post-processing chain
   parses the tag and splits records into kept (VALID) and dropped
   (INVALID) streams.  Parse failures default to VALID.

The kept stream is written to ``{output_dir}/{env}/final_result.jsonl``
so downstream ``data_transformation`` can consume it via the normal
``env.raw_train_data`` path (re-pointed at this stage's output in the
model config).

Per-env output layout:

  {output_dir}/{env_name}/
  ├── final_result.jsonl        <- VALID records, read by data_transformation
  ├── phase1_regex/
  │   ├── prefiltered.jsonl     <- regex kept
  │   ├── regex_dropped.jsonl   <- regex dropped (audit)
  │   ├── prefilter_stats.json  <- regex phase stats
  │   └── logs/                 <- regex Slurm logs
  └── phase2_llm/
      ├── output.jsonl          <- raw LLM replies (NeMo Gym, under gym/)
      ├── parsed.jsonl          <- LLM output with validate_tag attached
      ├── parsed_parse_log.txt  <- parse audit
      ├── llm_dropped.jsonl     <- LLM dropped (audit)
      ├── llm_filter_stats.json <- LLM phase stats
      └── generation-logs/      <- reply-collection and postprocess logs
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from nvfinance.stages.shared.gym_generation import check_rollout_config, plan_generation
from nvflow.execution import PlannedExecutionStage
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan, TaskPlan

# Internal artefact names (not user-facing -- see module docstring for layout).
_PHASE1_SUBDIR = "phase1_regex"
_PHASE2_SUBDIR = "phase2_llm"
_PREFILTERED = "prefiltered.jsonl"
_REGEX_DROPPED = "regex_dropped.jsonl"
_PREFILTER_STATS = "prefilter_stats.json"
_LLM_GEN_OUTPUT = "output.jsonl"
_PARSED = "parsed.jsonl"
_LLM_DROPPED = "llm_dropped.jsonl"
_LLM_FILTER_STATS = "llm_filter_stats.json"

_UTILS_MODULE = "nvfinance.utils.rl"


class ValidateQuestionsStage(PlannedExecutionStage):
    """GRPO data-quality pre-filter that runs before data_transformation."""

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import (
            StagePlan,
            declare_task_outputs,
            internalize_dependencies,
            plan_run_cmd,
            rekey_tasks,
        )
        from nvflow.integrations.nemo_gym.environments import resolve_environments

        config = context.config
        environments = resolve_environments(config)
        source_data = config["source_data"]
        output_dir = config["output_dir"]
        source_filename = config.get("source_filename", "final_result.jsonl")
        final_filename = config.get("final_filename", "final_result.jsonl")

        tasks: list[TaskPlan] = []
        for env_name in environments:
            env_output_dir = Path(output_dir) / env_name
            phase1_dir = env_output_dir / _PHASE1_SUBDIR
            phase2_dir = env_output_dir / _PHASE2_SUBDIR
            source_file = Path(source_data) / source_filename
            prefiltered_file = phase1_dir / _PREFILTERED
            final_file = env_output_dir / final_filename

            # Step A: regex prefilter (CPU) -> phase1_regex/. The script skips
            # by default when its outputs already exist; pass ``--force`` to rerun it.
            regex_cmd = build_python_cmd(
                f"{_UTILS_MODULE}.regex_prefilter_questions",
                input_file=source_file,
                output_kept=prefiltered_file,
                output_dropped=phase1_dir / _REGEX_DROPPED,
                stats_file=phase1_dir / _PREFILTER_STATS,
            )
            phase1_expname = f"{context.expname}-{env_name}-phase1-regex"
            with declare_task_outputs(output_file=prefiltered_file):
                phase1 = plan_run_cmd(
                    context,
                    regex_cmd,
                    cluster=context.target.cluster,
                    log_dir=str(phase1_dir / "logs"),
                    expname=phase1_expname,
                    run_after=list(context.run_after) or None,
                )

            # Step B: LLM classifier, then parse + apply in one process
            # (``postprocess_validate``) -> phase2_llm/ and final_result.jsonl.
            # ``--raw_sdg_source`` restores the SDG-original reasoning_content per
            # VALID record, since the judge's reasoning replaces it.
            postprocess_cmd = build_python_cmd(
                f"{_UTILS_MODULE}.postprocess_validate",
                llm_output=phase2_dir / _LLM_GEN_OUTPUT,
                parsed_jsonl=phase2_dir / _PARSED,
                final_kept=final_file,
                dropped=phase2_dir / _LLM_DROPPED,
                stats=phase2_dir / _LLM_FILTER_STATS,
                raw_sdg_source=source_data,
                raw_sdg_filename=source_filename,
            )
            # The terminal phase carries the environment's expname, so downstream
            # `dependencies: [validate_questions]` waits on its final phase.
            generation = plan_generation(
                context,
                expname=f"{context.expname}-{env_name}",
                label=f"{env_name}.llm",
                input_file=str(prefiltered_file),
                output_dir=str(phase2_dir),
                prompt_config=config["prompt_config"],
                rollout=config["rollout"],
                run_after=[phase1_expname],
                postprocess_cmd=postprocess_cmd,
                output_file=str(final_file),
            )
            tasks.extend(
                rekey_tasks(
                    phase1.tasks, stage=context.stage, prefix=f"{context.stage}.{env_name}.regex"
                )
            )
            tasks.extend(generation)
        return StagePlan(stage=context.stage, tasks=internalize_dependencies(tuple(tasks)))

    def validate_config(self, config: dict[str, Any]) -> None:
        """Basic sanity checks before submission."""
        for field in ("output_dir", "source_data", "prompt_config", "environments"):
            if not config.get(field):
                raise ValueError(
                    f"stages.validate_questions.{field} is required "
                    "(see validate_questions stage docstring for details)."
                )
        check_rollout_config(config, "validate_questions")
