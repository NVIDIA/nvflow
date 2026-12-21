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
# Adapted from NeMo-Skills (https://github.com/NVIDIA/NeMo-Skills) at commit
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/exp.py and
# nemo_skills/pipeline/utils/cluster.py: Copyright (c) 2024-2025, NVIDIA CORPORATION.
# Licensed under the Apache License, Version 2.0.
"""The NeMo-Run Slurm executor one planned task runs with.

Executors are built as NeMo-Skills built them, so submitted scripts are unchanged,
with NVFlow's submission policy: dependencies are ``afterok`` unless the cluster
says otherwise, superseded jobs are never waited on, the cluster's
``extra_sbatch_args`` apply to every job, jobs carry their workflow comment, and
the active project's code is packaged.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import nemo_run as run
from nemo_run.core.execution.slurm import SlurmExecutor, SlurmJobDetails

from nvflow.cluster import cluster_path, slurm_time_limit, target_tunnel
from nvflow.cluster.paths import cluster_mounts
from nvflow.integrations.nemo_run.policy import (
    active_job_comment,
    job_partition,
    parse_extra_sbatch_args,
)
from nvflow.project.packaging import (
    ProjectOverlayPackager,
    apply_project_environment,
    apply_project_packager,
)

ALWAYS_FORWARDED = (
    "AZURE_OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "NGC_API_KEY",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "WANDB_API_KEY",
)
"""Launcher variables every job receives when they are set."""


@dataclasses.dataclass(kw_only=True)
class JobDetails(SlurmJobDetails):
    """A job's log files: one for its batch script and one per step."""

    srun_prefix: str = "main"
    sbatch_prefix: str = ""

    def _log(self, name: str) -> Path:
        assert self.folder
        return Path(self.folder) / name

    @property
    def stdout(self) -> Path:
        return self._log(f"{self.sbatch_prefix}%j_sbatch.log")

    @property
    def stderr(self) -> Path:
        return self._log(f"{self.sbatch_prefix}%j_sbatch.log")

    @property
    def srun_stdout(self) -> Path:
        return self._log(f"{self.srun_prefix}%j_srun.log")

    @property
    def srun_stderr(self) -> Path:
        return self._log(f"{self.srun_prefix}%j_srun.log")

    @property
    def ls_term(self) -> str:
        assert self.folder
        return os.path.join(self.folder, "*%j_srun.log")


@dataclasses.dataclass(kw_only=True)
class RayJobDetails(JobDetails):
    """The log files of a job that runs a Ray cluster."""

    ray_log_prefix: str = "ray-%j-"

    @property
    def ls_term(self) -> str:
        assert self.folder
        return os.path.join(self.folder, "ray-%j-job*")


def job_environment(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the variables every job of a cluster exports.

    Each ``required_env_vars`` entry is ``NAME=value`` or a launcher variable that
    must be set. Each ``env_vars`` entry is ``NAME=value`` or a launcher variable
    forwarded when set, as are ``ALWAYS_FORWARDED``. A value holding ``$`` expands on
    the launcher, and only when the launcher has that variable itself. HF_TOKEN
    falls back to the Hugging Face token file, NGC_API_KEY to NVIDIA_API_KEY.
    """
    environment: dict[str, str] = {}
    for entry in config.get("required_env_vars", []):
        if "=" in entry:
            if entry.count("=") != 1:
                raise ValueError(
                    f"Invalid required environment variable format for {entry.split('=', 1)[0]}: "
                    "its value must not contain '='"
                )
            name, value = entry.split("=")
            environment[name.strip()] = value.strip()
        elif entry in os.environ:
            environment[entry] = os.environ[entry]
        else:
            raise ValueError(f"Required environment variable {entry} not found.")
    forwarded = set(ALWAYS_FORWARDED)
    for entry in config.get("env_vars", []):
        if "=" in entry:
            if entry.count("=") != 1:
                raise ValueError(
                    f"Invalid optional environment variable format for {entry.split('=', 1)[0]}: "
                    "its value must not contain '='"
                )
            name, value = entry.split("=")
            environment[name.strip()] = value.strip()
            forwarded.discard(name.strip())
        else:
            forwarded.add(entry.strip())
    for name in sorted(forwarded):
        if name in os.environ:
            environment[name] = os.environ[name]
        elif name == "HF_TOKEN" and (token := _hugging_face_token()):
            environment[name] = token
    for name, value in environment.items():
        if "$" in value:
            if name not in os.environ:
                raise ValueError(
                    f"Cannot resolve environment variable {name} inside its placeholder value; "
                    f"the launcher does not set {name}"
                )
            environment[name] = os.path.expandvars(value)
    if "NGC_API_KEY" not in environment and "NVIDIA_API_KEY" in environment:
        environment["NGC_API_KEY"] = environment["NVIDIA_API_KEY"]
    return environment


def _hugging_face_token() -> str:
    try:
        from huggingface_hub import get_token
    except ImportError:
        return ""
    return str(get_token() or "")


def slurm_executor(
    config: Mapping[str, Any],
    *,
    container: str,
    nodes: int,
    tasks_per_node: int,
    gpus_per_node: int | None,
    job_name: str,
    log_dir: str | None,
    log_prefix: str = "main",
    partition: str | None = None,
    account: str | None = None,
    dependencies: list[str] | None = None,
    excluded_dependencies: Collection[str] = (),
    sbatch_kwargs: Mapping[str, Any] | None = None,
    overlap: bool = False,
    with_ray: bool = False,
    ray_template: str | None = None,
    environment: Mapping[str, Any] | None = None,
    het_group: int | None = None,
    het_groups: int = 1,
) -> SlurmExecutor:
    """Return the executor of one task; *environment* adds to the cluster's variables.

    A job without GPUs runs on ``cpu_partition`` when there is one, exclusively.
    *sbatch_kwargs* override the executor's own settings where they name one and
    become extra ``#SBATCH`` options otherwise. With *het_group*, the executor is
    that component of a heterogeneous job of *het_groups*, and finds every
    component's first node.
    """
    cluster = dict(config)
    cluster.setdefault("dependency_type", "afterok")
    if environment:
        cluster["env_vars"] = [
            *cluster.get("env_vars", []),
            *(f"{name}={value}" for name, value in environment.items()),
        ]
    cluster = apply_project_environment(cluster)
    if dependencies and excluded_dependencies:
        dependencies = [
            handle for handle in dependencies if handle not in excluded_dependencies
        ] or None
    options = {**parse_extra_sbatch_args(cluster), **(sbatch_kwargs or {})}
    comment = active_job_comment()
    if comment and "comment" not in options:
        options["comment"] = comment

    variables = job_environment(cluster)
    if het_group is None:
        variables["SLURM_MASTER_NODE"] = _first_node("SLURM_JOB_NODELIST")
    else:
        variables["SLURM_MASTER_NODE"] = _first_node(f"SLURM_JOB_NODELIST_HET_GROUP_{het_group}")
        for group in range(het_groups):
            variables[f"SLURM_MASTER_NODE_HET_GROUP_{group}"] = _first_node(
                f"SLURM_JOB_NODELIST_HET_GROUP_{group}"
            )
    partition = job_partition(cluster, partition, gpus_per_node)
    if not gpus_per_node and partition == cluster.get("cpu_partition"):
        options["exclusive"] = True
    executor_fields = {field.name for field in dataclasses.fields(SlurmExecutor)}
    additional = {
        key: cluster[key] for key in ("mail_type", "mail_user") if cluster.get(key) is not None
    }
    additional.update({key: value for key, value in options.items() if key not in executor_fields})
    srun_args = [
        "--no-container-mount-home",
        "--mpi=pmix",
        "--wait=10",
        "--kill-on-bad-exit=1",
        f"--ntasks-per-node={tasks_per_node}",
        f"--nodes={nodes}",
        f"--container-env={','.join(name.strip() for name in variables)}",
    ]
    if overlap:
        srun_args.append("--overlap")
    gpus_disabled = cluster.get("disable_gpus_per_node", False)
    if not gpus_disabled and gpus_per_node is not None:
        srun_args.append(f"--gpus-per-node={gpus_per_node}")
    details = RayJobDetails if with_ray else JobDetails
    parameters: dict[str, Any] = {
        "account": account or cluster["account"],
        "partition": partition,
        "nodes": nodes,
        "ntasks_per_node": tasks_per_node,
        "tunnel": target_tunnel(cluster),
        "container_image": container,
        "container_mounts": cluster_mounts(cluster),
        "time": slurm_time_limit(cluster, partition, with_save_delay=False),
        "additional_parameters": additional,
        "packager": run.Packager(),
        "gpus_per_node": None if gpus_disabled else gpus_per_node,
        "srun_args": srun_args,
        "job_details": details(
            job_name=cluster.get("job_name_prefix", "") + job_name,
            folder=cluster_path(cluster, log_dir),
            srun_prefix=f"{log_prefix}_{job_name}_",
            sbatch_prefix=f"{job_name}_",
        ),
        "wait_time_for_group_job": 0.01,
        "monitor_group_job_wait_time": 20,
        "dependencies": dependencies,
        "dependency_type": cluster["dependency_type"],
        "heterogeneous": het_group is not None,
        "env_vars": variables,
    }
    if ray_template is not None:
        parameters["ray_template"] = ray_template
    if hasattr(SlurmExecutor, "poll_estimated_start_time"):
        parameters["poll_estimated_start_time"] = False
    parameters.update({key: value for key, value in options.items() if key in executor_fields})
    executor = apply_project_packager(SlurmExecutor(**parameters))
    if not isinstance(executor.packager, ProjectOverlayPackager):
        raise RuntimeError("A Slurm submission packages its project's code; no project is active")
    return executor


def _first_node(nodelist: str) -> str:
    return f"$(scontrol show hostnames ${nodelist} | head -n1)"


def patch_heterogeneous_dependencies() -> None:
    """Make NeMo-Run put a heterogeneous job's dependency in every component of its script.

    NeMo-Run writes ``--dependency`` after the last ``#SBATCH hetjob``, where Slurm
    applies it to the last component only. In an experiment with dependencies between
    its own jobs, NeMo-Run replaces the executor's dependencies after rendering, so
    one on another experiment is left only in the script. Applying it again does nothing.
    """
    from nemo_run.core.execution.slurm import SlurmBatchRequest

    original = SlurmBatchRequest.materialize
    if getattr(original, "_nvflow_heterogeneous_dependencies", False):
        return

    @functools.wraps(original)
    def materialize(self: Any) -> str:
        executor = self.executor
        if not executor.heterogeneous or not executor.dependencies:
            return original(self)
        dependencies = executor.dependencies
        additional_parameters = executor.additional_parameters
        executor.additional_parameters = {
            **(additional_parameters or {}),
            "dependency": f"{executor.dependency_type}:{':'.join(executor.parse_deps())}",
        }
        executor.dependencies = []
        try:
            return original(self)
        finally:
            executor.dependencies = dependencies
            executor.additional_parameters = additional_parameters

    materialize._nvflow_heterogeneous_dependencies = True  # type: ignore[attr-defined]
    SlurmBatchRequest.materialize = materialize  # type: ignore[method-assign]


__all__ = [
    "ALWAYS_FORWARDED",
    "JobDetails",
    "RayJobDetails",
    "job_environment",
    "patch_heterogeneous_dependencies",
    "slurm_executor",
]
