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
"""Plan an independent CPU task for cross-run and within-run Gym comparison."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from nvflow.core.workflow_structure import reject_unknown_options
from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd
from nvflow.integrations.nemo_gym.contracts import require_contract_version
from nvflow.integrations.nemo_gym.trace_pairs import (
    FILES,
    OPTIONS,
    SUMMARY_OPTIONS,
    validate_options,
    validate_summary,
)

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan


class _TraceStage(PlannedExecutionStage):
    options: set[str]
    operation: str

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import plan_run_cmd

        cfg = dict(context.config)
        output = cfg["output_dir"].rstrip("/")
        options = {k: cfg[k] for k in self.options if k in cfg}
        command = build_python_cmd(
            "nvflow.integrations.nemo_gym.workers.analyze_traces",
            operation=self.operation,
            options=json.dumps(options, sort_keys=True),
        )
        with declare_task_outputs(
            *(
                ArtifactDeclaration(name.split(".")[0], f"{output}/{name}")
                for name in (*FILES, "completion.json")
            )
        ):
            return plan_run_cmd(
                context,
                command,
                cluster=context.target.cluster,
                container=cfg.get("container") or "nemo-gym",
                installation_command=cfg.get("installation_command"),
                log_dir=f"{output}/logs",
                output_dir=output,
                expname=context.expname,
                run_after=list(context.run_after) or None,
                sbatch_kwargs=None,
            )


class AnalyzeTracesStage(_TraceStage):
    options = OPTIONS
    operation = "compare"

    def validate_config(self, config: dict[str, Any]) -> None:
        require_contract_version(config.get("contract_version"))
        reject_unknown_options(config, OPTIONS, "analyze_traces")
        validate_options(config)


class SummarizeTracesStage(_TraceStage):
    options = SUMMARY_OPTIONS
    operation = "summarize"

    def validate_config(self, config: dict[str, Any]) -> None:
        require_contract_version(config.get("contract_version"))
        reject_unknown_options(config, SUMMARY_OPTIONS, "summarize_traces")
        validate_summary(config)
