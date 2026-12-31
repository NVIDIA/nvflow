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

"""Merge SFT trace sets into one shuffled training file and a validation file."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvfinance.utils.sft.merge_sft_traces"
OUTPUTS = {"train": "train.jsonl", "validation": "validation.jsonl", "report": "report.json"}
_SETS = ("traces", "rollouts", "validation")
_OPTIONS = {*_SETS, "exclude", "teacher", "seed", "output_dir"}


class MergeSFTTracesStage(PlannedExecutionStage):
    """Write ``train.jsonl``, ``validation.jsonl`` and ``report.json`` in one job.

    See :mod:`nvfinance.utils.sft.merge_sft_traces`. ``traces``, ``rollouts`` and
    ``validation`` map set names to files, ``exclude`` lists files of questions that
    training skips, and ``teacher`` names the raw rollouts' teacher.
    """

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import default_cpu_container, plan_run_cmd

        config = dict(context.config)
        output_dir = str(config["output_dir"]).rstrip("/")
        command = build_python_cmd(
            WORKER,
            **{name: json.dumps(dict(config.get(name) or {})) for name in _SETS},
            exclude=json.dumps(list(config.get("exclude") or [])),
            teacher=str(config.get("teacher") or ""),
            seed=int(config.get("seed", 42)),
            output_dir=output_dir,
        )
        with declare_task_outputs(
            *(ArtifactDeclaration(name, f"{output_dir}/{file}") for name, file in OUTPUTS.items())
        ):
            return plan_run_cmd(
                context,
                command,
                cluster=context.target.cluster,
                container=str(config.get("container") or default_cpu_container(context)),
                log_dir=f"{output_dir}/logs",
                output_dir=output_dir,
                expname=context.expname,
                run_after=list(context.run_after) or None,
                sbatch_kwargs=None,
            )

    def validate_config(self, config: dict[str, Any]) -> None:
        from nvflow.core.workflow_structure import reject_unknown_options

        reject_unknown_options(config, _OPTIONS, "merge_sft_traces stage")
        for name in _SETS:
            files = config.get(name) or {}
            if not isinstance(files, Mapping) or not all(
                isinstance(path, str) and path for path in files.values()
            ):
                raise ValueError(f"'{name}' must map set names to files")
        if not (config.get("traces") or config.get("rollouts")):
            raise ValueError("'traces' or 'rollouts' must name at least one training set")
        exclude = config.get("exclude") or []
        if (
            isinstance(exclude, str)
            or not isinstance(exclude, Sequence)
            or not all(isinstance(path, str) and path for path in exclude)
        ):
            raise ValueError("'exclude' must list files")
        if config.get("rollouts") and not config.get("teacher"):
            raise ValueError("'teacher' must name the raw rollouts' teacher")
        seed = config.get("seed", 42)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("'seed' must be an integer")
        if not config.get("output_dir"):
            raise ValueError("'output_dir' is required in the merge_sft_traces stage")


__all__ = ["MergeSFTTracesStage"]
