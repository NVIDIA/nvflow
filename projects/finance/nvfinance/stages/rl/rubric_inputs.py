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

"""Turn a dataset's teacher traces into rubric-generation input."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nvfinance.utils.rl.rubric_inputs import CONTEXT_CHARS, CONTEXT_MODES
from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvfinance.utils.rl.rubric_inputs"
OUTPUTS = {"inputs": "inputs.jsonl", "report": "report.json"}
_OPTIONS = {"traces", "output_dir", "context", "context_chars", "max_records"}


class RubricInputsStage(PlannedExecutionStage):
    """Write ``inputs.jsonl`` for ``rubric.build`` and a ``report.json``.

    See :mod:`nvfinance.utils.rl.rubric_inputs`. ``traces`` is a
    ``select_traces`` output, ``context`` is ``trace`` or ``none``, and
    ``max_records``, when set, keeps the first records only.
    """

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import plan_run_cmd

        config = dict(context.config)
        output_dir = str(config["output_dir"]).rstrip("/")
        flags: dict[str, Any] = {
            "traces": str(config["traces"]),
            "output_dir": output_dir,
            "context": str(config.get("context") or "trace"),
            "context_chars": int(config.get("context_chars") or CONTEXT_CHARS),
        }
        if config.get("max_records") is not None:
            flags["max_records"] = int(config["max_records"])
        with declare_task_outputs(
            *(ArtifactDeclaration(name, f"{output_dir}/{file}") for name, file in OUTPUTS.items())
        ):
            return plan_run_cmd(
                context,
                build_python_cmd(WORKER, **flags),
                cluster=context.target.cluster,
                container=str(config.get("container") or "nemo-gym"),
                log_dir=f"{output_dir}/logs",
                output_dir=output_dir,
                expname=context.expname,
                run_after=list(context.run_after) or None,
                sbatch_kwargs=None,
                installation_command=config.get("installation_command"),
            )

    def validate_config(self, config: dict[str, Any]) -> None:
        from nvflow.core.workflow_structure import reject_unknown_options

        reject_unknown_options(config, _OPTIONS, "rubric_inputs stage")
        for key in ("traces", "output_dir"):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError(f"'{key}' is required in the rubric_inputs stage")
        if config.get("context", "trace") not in CONTEXT_MODES:
            raise ValueError(f"'context' must be one of {CONTEXT_MODES}")
        for key in ("context_chars", "max_records"):
            value = config.get(key)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 1
            ):
                raise ValueError(f"'{key}' must be a positive integer")


__all__ = ["RubricInputsStage"]
