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
"""Plan read-only analysis of one or two completed finance rollout collections."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from nvfinance.utils.evaluation.trace_analysis import validate_options
from nvflow.core.workflow_structure import reject_unknown_options
from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvfinance.utils.evaluation.trace_analysis"


class AnalyzeTracesStage(PlannedExecutionStage):
    def validate_config(self, config: dict[str, Any]) -> None:
        reject_unknown_options(
            config,
            {"collections", "output_dir", "analyzer", "checks", "ai_summary"},
            "analyze_traces",
        )
        validate_options(config)

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import plan_run_cmd

        cfg = dict(context.config)
        output = cfg["output_dir"].rstrip("/")
        command = build_python_cmd(
            WORKER,
            collections=json.dumps(cfg["collections"], sort_keys=True),
            output_dir=output,
            analyzer=cfg["analyzer"],
            checks=json.dumps(cfg["checks"], sort_keys=True),
            **({"ai_summary": cfg["ai_summary"]} if cfg.get("ai_summary") else {}),
        )
        with declare_task_outputs(
            ArtifactDeclaration("assessments", f"{output}/assessments.jsonl"),
            ArtifactDeclaration("summary", f"{output}/summary.json"),
            ArtifactDeclaration("report", f"{output}/report.html"),
            ArtifactDeclaration("completion", f"{output}/completion.json"),
        ):
            return plan_run_cmd(
                context,
                command,
                cluster=context.target.cluster,
                container=cfg.get("container") or "nemo-skills",
                installation_command=cfg.get("installation_command"),
                log_dir=f"{output}/logs",
                output_dir=output,
                expname=context.expname,
                run_after=list(context.run_after) or None,
                sbatch_kwargs=None,
            )
