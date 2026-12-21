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
"""Apply NVFlow's submission policy to the deprecated paths that submit through NeMo-Skills.

NVFlow's own Slurm lowering applies the policy in :mod:`nvflow.integrations.nemo_run.policy`
directly. :func:`apply_sbatch_args_autopatch` patches
``nemo_skills.pipeline.utils.exp.get_executor``, the single funnel through which
NeMo-Skills creates every ``SlurmExecutor``, to apply it too. It also replaces
aliases captured by already-imported pipeline modules; modules imported later
receive the patched function from ``exp``. NeMo-Skills takes its SSH tunnels, the
experiment whose packaged code it reuses, and earlier experiments' job handles
from NVFlow, so jobs NVFlow submits itself and those NeMo-Skills submits share one
connection, one code upload and one status lookup per experiment.

The policy's names remain importable here for existing callers.
"""

from __future__ import annotations

import functools
import sys
from typing import Any

from nvflow.integrations.nemo_run.policy import (
    active_job_comment,
    dependency_sbatch_kwargs,
    excluded_jobs,
    job_comment,
    jobs_excluded_from_dependencies,
    parse_extra_sbatch_args,
)

__all__ = [
    "active_job_comment",
    "apply_sbatch_args_autopatch",
    "dependency_sbatch_kwargs",
    "job_comment",
    "jobs_excluded_from_dependencies",
    "parse_extra_sbatch_args",
]

_PATCHED = False
_PATCHED_ATTRIBUTES: list[tuple[Any, str, Any]] = []


def apply_sbatch_args_autopatch() -> None:
    """Wrap ``get_executor`` so every Slurm submission honours ``extra_sbatch_args``.

    Patches both the home module (``exp``) and the ``utils`` package
    re-export so callers that import via either path see the wrapper.

    Safe to call repeatedly; subsequent calls are no-ops.  Silently does
    nothing if ``nemo-skills`` isn't importable.
    """
    global _PATCHED
    if _PATCHED:
        return

    try:
        import nemo_skills.pipeline.utils.exp as exp_mod
        import nemo_skills.pipeline.utils.mounts as mounts_mod
    except ImportError:
        return

    _PATCHED = True

    _original_get_executor = exp_mod.get_executor
    _original_get_packager = exp_mod.get_packager

    @functools.wraps(_original_get_executor)
    def _patched_get_executor(cluster_config, *args, **kwargs):
        cluster_config = dict(cluster_config)
        cluster_config.setdefault("dependency_type", "afterok")
        if kwargs.get("dependencies") and excluded_jobs():
            kwargs["dependencies"] = [
                handle for handle in kwargs["dependencies"] if handle not in excluded_jobs()
            ] or None
        extras = parse_extra_sbatch_args(cluster_config)
        if extras:
            existing = kwargs.get("sbatch_kwargs") or {}
            merged = {**extras, **existing}
            kwargs["sbatch_kwargs"] = merged
        comment = active_job_comment()
        if comment and "comment" not in (kwargs.get("sbatch_kwargs") or {}):
            kwargs["sbatch_kwargs"] = {**(kwargs.get("sbatch_kwargs") or {}), "comment": comment}
        from nvflow.project.packaging import apply_project_environment, apply_project_packager

        cluster_config = apply_project_environment(cluster_config)
        executor = _original_get_executor(cluster_config, *args, **kwargs)
        return apply_project_packager(executor)

    @functools.wraps(_original_get_packager)
    def _patched_get_packager(extra_package_dirs=None):
        from nvflow.project.packaging import get_submission_base_packager

        return get_submission_base_packager(_original_get_packager, extra_package_dirs)

    _original_check_mounts = mounts_mod.check_remote_mount_directories

    @functools.wraps(_original_check_mounts)
    def _patched_check_mounts(directories, cluster_config, exit_on_failure=True):
        from nvflow.cluster.files import check_remote_mount_directories

        return check_remote_mount_directories(
            directories,
            cluster_config,
            exit_on_failure=exit_on_failure,
        )

    replacements: list[tuple[str, Any, Any]] = [
        ("get_executor", _original_get_executor, _patched_get_executor),
        ("get_packager", _original_get_packager, _patched_get_packager),
        ("check_remote_mount_directories", _original_check_mounts, _patched_check_mounts),
    ]
    cluster_mod = sys.modules.get("nemo_skills.pipeline.utils.cluster")
    original_tunnel_cache = getattr(cluster_mod, "_get_tunnel_cached", None)
    if original_tunnel_cache is not None:
        from nvflow.cluster.access import cached_ssh_tunnel

        replacements.append(("_get_tunnel_cached", original_tunnel_cache, cached_ssh_tunnel))
    from nvflow.integrations.nemo_run.experiments import CODE_REUSE, experiment_handles

    for attribute, replacement in (
        ("REUSE_CODE_EXP", CODE_REUSE),
        ("get_exp_handles", experiment_handles),
    ):
        original = getattr(exp_mod, attribute, None)
        if original is not None:
            replacements.append((attribute, original, replacement))
    for module_name, module in tuple(sys.modules.items()):
        if not module_name.startswith("nemo_skills.pipeline") or module is None:
            continue
        for attribute, original, replacement in replacements:
            if getattr(module, attribute, None) is original:
                setattr(module, attribute, replacement)
                _PATCHED_ATTRIBUTES.append((module, attribute, original))

    try:
        from nvflow.integrations.nemo_run.executors import patch_heterogeneous_dependencies
    except ImportError:
        return
    patch_heterogeneous_dependencies()


def _reset_for_tests() -> None:
    """Test-only hook: clear the idempotency flag and undo monkey-patches."""
    global _PATCHED
    if not _PATCHED:
        return
    for module, attribute, original in _PATCHED_ATTRIBUTES:
        setattr(module, attribute, original)
    _PATCHED_ATTRIBUTES.clear()
    _PATCHED = False
