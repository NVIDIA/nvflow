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
"""Planned jobs of command groups, and the task plans they become.

A planned job is a dict with its ``name``, its ``group`` (or ``groups`` when its
groups run as one heterogeneous Slurm job), the ``dependencies`` it waits on (planned
jobs, or names of other experiments) and its logical ``role``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from nvflow.execution.contracts import (
    ArtifactDeclaration,
    CommandPlan,
    DependencyPlan,
    ResourceRequest,
    StagePlan,
    TaskPlan,
)
from nvflow.integrations.model_servers.spec import ModelServer

PlannedJobs = list[dict[str, Any]]


@dataclass
class HardwareConfig:
    """What one group of a job requests from the scheduler."""

    partition: str | None = None
    account: str | None = None
    num_gpus: int | None = None
    num_nodes: int | None = None
    num_tasks: int | None = 1
    sbatch_kwargs: dict[str, Any] | None = None


@dataclass
class Command:
    """One command of a group, run in *container*."""

    script: Any
    container: str
    name: str = "command"


@dataclass
class CommandGroup:
    """Commands that share one allocation."""

    commands: list[Command]
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    name: str | None = None
    log_dir: str | None = None


def _is_model_server(script: object) -> bool:
    if isinstance(script, ModelServer):
        return True
    # Until NeMo-Skills is removed, its ServerScript plans as a server too. Holding one
    # means NeMo-Skills is already imported, so this never imports it.
    servers = sys.modules.get("nemo_skills.pipeline.utils.scripts.server")
    return servers is not None and isinstance(script, servers.ServerScript)


def stage_plan_from_jobs(
    stage: str,
    jobs: Sequence[dict[str, Any]],
    *,
    output_dir: str | None = None,
    task_prefix: str | None = None,
    experiment_name: str | None = None,
) -> StagePlan:
    """Convert planned jobs into tasks, without submitting them."""
    if not jobs:
        return StagePlan.noop(stage, "no jobs were produced")

    prefix = task_prefix or stage
    task_ids = {id(job): f"{prefix}.{index}" for index, job in enumerate(jobs)}
    tasks = []
    for index, job in enumerate(jobs):
        groups = job.get("groups") or [job.get("group")]
        groups = [group for group in groups if group is not None]
        # hostname_ref() needs every heterogeneous group index before any script renders.
        heterogeneous = len(groups) > 1
        for group_index, group in enumerate(groups):
            for command in group.commands:
                command.script.het_group_index = group_index if heterogeneous else None
        commands = []
        resources = []
        group_log_dirs = {}
        for group_index, group in enumerate(groups):
            hardware = group.hardware
            group_name = str(group.name or f"group-{group_index}")
            group_log_dirs[group_name] = getattr(group, "log_dir", None)
            resources.append(
                ResourceRequest(
                    role=group_name,
                    nodes=hardware.num_nodes or 1,
                    gpus_per_node=hardware.num_gpus,
                    tasks_per_node=hardware.num_tasks or 1,
                    partition=hardware.partition,
                    account=hardware.account,
                    exclusive=(hardware.sbatch_kwargs or {}).get("exclusive"),
                )
            )
            for command in group.commands:
                inline = getattr(command.script, "inline", "")
                rendered = str(inline() if callable(inline) else inline)
                service = _is_model_server(command.script)
                readiness = None
                if service:
                    readiness = getattr(command.script, "nvflow_readiness", None)
                    if not isinstance(readiness, str) or not readiness:
                        raise ValueError(
                            "A model server must declare an executable nvflow_readiness contract"
                        )
                commands.append(
                    CommandPlan(
                        command=rendered,
                        container=str(command.container),
                        runtime_role=str(command.container),
                        role=str(command.name or group.name or "main"),
                        runtime_template=False,
                        group=group_name,
                        kind=("service" if service else "command"),
                        readiness=readiness,
                        ray_application=(
                            job.get("role") in {"collect-rollouts", "rejudge-rollouts"}
                            and not service
                        ),
                    )
                )

        dependencies = []
        dependency_condition = _group_dependency_condition(groups)
        for dependency in job.get("dependencies") or []:
            internal_id = task_ids.get(id(dependency))
            dependencies.append(
                DependencyPlan(
                    upstream=internal_id or str(dependency),
                    condition=dependency_condition,
                    external=internal_id is None,
                )
            )
        outputs = (
            (
                ArtifactDeclaration(
                    name="output",
                    path=output_dir,
                    kind="directory",
                ),
            )
            if output_dir and index == len(jobs) - 1
            else ()
        )
        tasks.append(
            TaskPlan(
                task_id=task_ids[id(job)],
                stage=stage,
                name=str(job["name"]),
                operation="command_groups",
                commands=tuple(commands),
                resources=tuple(resources),
                dependencies=tuple(dependencies),
                outputs=outputs,
                parameters={
                    "experiment_name": job.get(
                        "_nvflow_experiment",
                        experiment_name,
                    ),
                    "job_index": index,
                    "logical_role": job.get("role"),
                    "managed_model_paths": tuple(job.get("_nvflow_managed_model_paths") or ()),
                    "group_log_dirs": group_log_dirs,
                },
            )
        )
    return StagePlan(stage=stage, tasks=tuple(tasks))


def _group_dependency_condition(
    groups: Sequence[Any],
) -> Literal["after_success", "after_start", "after_any"]:
    dependency_types = {
        (group.hardware.sbatch_kwargs or {}).get("dependency_type")
        for group in groups
        if (group.hardware.sbatch_kwargs or {}).get("dependency_type")
    }
    if len(dependency_types) > 1:
        raise ValueError(
            "Job groups disagree on dependency_type: " + ", ".join(sorted(dependency_types))
        )
    dependency_type = next(iter(dependency_types), None)
    if dependency_type == "afterany":
        return "after_any"
    if dependency_type == "after":
        return "after_start"
    return "after_success"


__all__ = [
    "Command",
    "CommandGroup",
    "HardwareConfig",
    "PlannedJobs",
    "stage_plan_from_jobs",
]
