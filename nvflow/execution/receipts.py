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
"""Non-durable scheduler receipts for submitted launch plans."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from nvflow.execution.contracts import LaunchPlan
from nvflow.project.provenance import ProjectProvenance


@dataclass
class SubmissionCapture:
    """Authoritative handles returned by commands in one workflow submission."""

    _handles: dict[str, list[str]]

    def record(self, experiment: str, result: Any) -> None:
        handles = self._handles.setdefault(experiment, [])
        for handle in _submission_handles(result):
            if handle not in handles:
                handles.append(handle)

    def handles_by_experiment(self) -> dict[str, tuple[str, ...]]:
        return {name: tuple(handles) for name, handles in self._handles.items()}


_ACTIVE_CAPTURE: ContextVar[SubmissionCapture | None] = ContextVar(
    "nvflow_submission_capture",
    default=None,
)


@contextmanager
def capture_submissions() -> Iterator[SubmissionCapture]:
    """Collect command results without reconstructing live experiments."""
    capture = SubmissionCapture(_handles={})
    token = _ACTIVE_CAPTURE.set(capture)
    try:
        yield capture
    finally:
        _ACTIVE_CAPTURE.reset(token)


def record_submission(experiment: str, result: Any) -> None:
    """Record the job handles of submitted *result* under *experiment*, while capturing."""
    capture = _ACTIVE_CAPTURE.get()
    if capture is not None and experiment:
        capture.record(experiment, result)


def _submission_handles(result: Any) -> tuple[str, ...]:
    if result is None:
        return ()
    if isinstance(result, list | tuple):
        return tuple(str(handle) for handle in result if handle)
    jobs = getattr(result, "jobs", ())
    if not isinstance(jobs, list | tuple):
        return ()
    handles: list[str] = []
    for job in jobs:
        handle = getattr(job, "handle", None)
        if handle:
            handles.append(str(handle))
        group_handles = getattr(job, "handles", ())
        if isinstance(group_handles, list | tuple):
            handles.extend(str(item) for item in group_handles if item)
    return tuple(dict.fromkeys(handles))


@dataclass(frozen=True)
class SubmittedTask:
    """Planned task and the experiment used for best-effort discovery."""

    task_id: str
    name: str
    experiment: str


@dataclass(frozen=True)
class SubmittedExperiment:
    """Best-effort live handles discovered at experiment granularity."""

    name: str
    scheduler_handles: tuple[str, ...] = ()
    discovery_complete: bool = False


@dataclass(frozen=True)
class SubmissionReceipt:
    """Non-durable result of submitting one launch plan."""

    plan_digest: str
    target: str
    plan_complete: bool
    opaque_stages: tuple[str, ...]
    tasks: tuple[SubmittedTask, ...]
    experiments: tuple[SubmittedExperiment, ...]
    provenance: ProjectProvenance | None = None
    engine: Literal["slurm", "ray"] = "slurm"
    execution_digest: str | None = None
    target_fingerprint: str | None = None
    controller_handle: str | None = None


def discover_submission_receipt(
    plan: LaunchPlan,
    *,
    captured_handles: Mapping[str, Sequence[str]] | None = None,
    engine: Literal["slurm", "ray"] = "slurm",
    execution_digest: str | None = None,
    target_fingerprint: str | None = None,
    controller_handle: str | None = None,
    experiment_handles: Callable[..., Sequence[str]] | None = None,
) -> SubmissionReceipt:
    """Discover live NeMo-Run handles for a plan after legacy submission.

    An experiment without captured handles is looked up with *experiment_handles*,
    when given.
    """
    experiment_names: list[str] = []
    submitted_tasks = []
    for task in plan.tasks:
        experiment = str(
            task.parameters.get("experiment_name") or task.parameters.get("expname") or task.name
        )
        if experiment not in experiment_names:
            experiment_names.append(experiment)
        submitted_tasks.append(
            SubmittedTask(
                task_id=task.task_id,
                name=task.name,
                experiment=experiment,
            )
        )
    submitted_experiments = []
    for experiment in experiment_names:
        handles: tuple[str, ...] = ()
        discovery_complete = False
        if captured_handles is not None and experiment in captured_handles:
            handles = tuple(str(handle) for handle in captured_handles[experiment])
            discovery_complete = True
        elif experiment_handles is not None:
            try:
                handles = tuple(
                    str(handle)
                    for handle in experiment_handles(
                        experiment,
                        ignore_finished=False,
                        ignore_exp_not_exists=True,
                    )
                )
                discovery_complete = True
            except (OSError, RuntimeError, ValueError):
                pass
        submitted_experiments.append(
            SubmittedExperiment(
                name=experiment,
                scheduler_handles=handles,
                discovery_complete=discovery_complete,
            )
        )
    return SubmissionReceipt(
        plan_digest=plan.digest,
        target=plan.target,
        plan_complete=plan.complete,
        opaque_stages=tuple(stage.stage for stage in plan.stages if stage.disposition == "opaque"),
        tasks=tuple(submitted_tasks),
        experiments=tuple(submitted_experiments),
        provenance=plan.provenance,
        engine=engine,
        execution_digest=execution_digest,
        target_fingerprint=target_fingerprint,
        controller_handle=controller_handle,
    )
