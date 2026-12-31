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

"""Merge datasets' GRPO splits for one Gym environment into one train and validation file."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvfinance.utils.rl.merge_grpo_data"
OUTPUTS = {
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "report": "report.json",
    "completion": "split.done",
}
_OPTIONS = {"splits", "env_name", "seed", "output_dir"}


class MergeGRPODataStage(PlannedExecutionStage):
    """Write one environment's merged ``train.jsonl``, ``val.jsonl`` and ``report.json`` in one job.

    See :mod:`nvfinance.utils.rl.merge_grpo_data`. ``splits`` maps dataset names to the
    folders ``prepare_grpo_data`` wrote.
    """

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import default_cpu_container, plan_run_cmd

        config = dict(context.config)
        output_dir = str(config["output_dir"]).rstrip("/")
        env_name = str(config.get("env_name") or "finance_sec_search")
        command = build_python_cmd(
            WORKER,
            splits=json.dumps(dict(config["splits"])),
            env_name=env_name,
            seed=int(config.get("seed", 42)),
            output_dir=output_dir,
        )
        with declare_task_outputs(
            *(
                ArtifactDeclaration(name, f"{output_dir}/{env_name}/{file}")
                for name, file in OUTPUTS.items()
            )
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

        reject_unknown_options(config, _OPTIONS, "merge_grpo_data stage")
        splits = config.get("splits") or {}
        if (
            not isinstance(splits, Mapping)
            or not splits
            or not all(isinstance(folder, str) and folder for folder in splits.values())
        ):
            raise ValueError("'splits' must map dataset names to prepare_grpo_data output folders")
        seed = config.get("seed", 42)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("'seed' must be an integer")
        if not config.get("output_dir"):
            raise ValueError("'output_dir' is required in the merge_grpo_data stage")


__all__ = ["MergeGRPODataStage"]
