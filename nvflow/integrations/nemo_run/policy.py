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
"""NVFlow's dependency policy and global sbatch arguments for the Slurm jobs it submits.

Cluster configs may declare global Slurm flags via ``extra_sbatch_args``
(e.g. ``--qos=xlarge_qos``, ``--exclusive``).  These must reach the
generated sbatch script for every stage — SDG, SFT, eval, and GRPO.

NVFlow defaults omitted ``dependency_type`` to ``afterok`` so ordinary
downstream work is fail-closed. Explicit retry and analyze jobs opt into
``afterany`` through :func:`dependency_sbatch_kwargs`.

A ``run_after`` experiment expands into every pending job in it, including
services that end by cancellation and retry attempts that a later attempt
supersedes. Jobs therefore never wait on the jobs recorded in
:func:`jobs_excluded_from_dependencies`.

Jobs created inside :func:`job_comment` carry its comment, which ``nvflow status``
reads to tell the workflow and stage of each job. A comment the cluster's
``extra_sbatch_args`` or the task's ``sbatch_kwargs`` already set wins; ``status``
then gives such a job the label of the jobs submitted with it, when they all carry
the same one.

Imports nothing heavier than the standard library, so planning can use it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

_EXCLUDED_JOBS: set[str] = set()
_JOB_COMMENT: list[str] = []


@contextlib.contextmanager
def jobs_excluded_from_dependencies() -> Iterator[set[str]]:
    """Yield the set of job handles no job in this submission may wait on."""
    _EXCLUDED_JOBS.clear()
    try:
        yield _EXCLUDED_JOBS
    finally:
        _EXCLUDED_JOBS.clear()


def excluded_jobs() -> set[str]:
    """Return the job handles no job submitted now may wait on."""
    return _EXCLUDED_JOBS


@contextlib.contextmanager
def job_comment(comment: str) -> Iterator[None]:
    """Give every Slurm job created inside the block *comment* as its job comment."""
    _JOB_COMMENT.append(comment)
    try:
        yield
    finally:
        _JOB_COMMENT.pop()


def active_job_comment() -> str | None:
    """Return the comment jobs created now receive, if any."""
    return _JOB_COMMENT[-1] if _JOB_COMMENT else None


def parse_extra_sbatch_args(cluster_config: dict | None) -> dict[str, Any]:
    """Parse ``extra_sbatch_args`` list into a kwargs dict.

    Accepts entries like ``--qos=xlarge_qos`` (value) or ``--exclusive``
    (boolean flag).  Leading dashes are stripped.  Empty / non-string
    entries are skipped so malformed YAML doesn't crash submission.
    """
    if not cluster_config:
        return {}
    out: dict[str, Any] = {}
    for arg in cluster_config.get("extra_sbatch_args") or []:
        if not isinstance(arg, str):
            continue
        key, sep, val = arg.lstrip("-").partition("=")
        if not key:
            continue
        out[key] = val if sep else True
    return out


def job_partition(
    cluster_config: Mapping[str, Any], partition: str | None, gpus_per_node: int | None
) -> str | None:
    """Return a job's partition: its own, else the cluster's, ``cpu_partition`` first for CPU jobs."""
    if gpus_per_node:
        return partition or cluster_config.get("partition")
    return partition or cluster_config.get("cpu_partition") or cluster_config.get("partition")


def dependency_sbatch_kwargs(
    sbatch_kwargs: dict[str, Any] | None,
    *,
    continue_after_failure: bool,
) -> dict[str, Any] | None:
    """Keep ``afterok`` by default and opt retry/postprocess edges into ``afterany``."""
    merged = dict(sbatch_kwargs or {})
    if continue_after_failure:
        merged["dependency_type"] = "afterany"
    return merged or None


__all__ = [
    "active_job_comment",
    "dependency_sbatch_kwargs",
    "excluded_jobs",
    "job_comment",
    "job_partition",
    "jobs_excluded_from_dependencies",
    "parse_extra_sbatch_args",
]
