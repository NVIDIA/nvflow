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
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/exp.py,
# declarative.py and mounts.py: Copyright (c) 2024-2025, NVIDIA CORPORATION.
# Licensed under the Apache License, Version 2.0.
"""NeMo-Run experiments that submit planned Slurm tasks.

An experiment holds the jobs one stage submits. A task waits on tasks of its own
experiment, or on every unfinished job of earlier experiments named in
*run_after*. The first experiment a process runs on a cluster packages the code,
and later ones link to that copy.
"""

from __future__ import annotations

import functools
import logging
import os
import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nvflow.cluster import is_mounted_path, target_tunnel
from nvflow.cluster.files import check_remote_mount_directories, create_cluster_directories
from nvflow.cluster.paths import cluster_mounts, container_path
from nvflow.core.installation import install_once_per_job

LOG = logging.getLogger(__name__)

CODE_REUSE: dict[str, Any] = {}
"""The first experiment run on each cluster, keyed by ``cluster_key``."""

_MAX_TASK_NAME = 100
CODE_ON_PATH = "export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && "
"""Prefix that runs a job's command in its packaged code, with that code importable."""


@dataclass(frozen=True)
class SlurmStep:
    """One command of a job, in *container*; a spanning step runs on every node of its group."""

    command: str
    container: str
    spans_group: bool = False


@dataclass(frozen=True)
class SlurmGroup:
    """Steps that share one allocation; a job of several groups is one heterogeneous job."""

    name: str
    steps: tuple[SlurmStep, ...]
    nodes: int | None = None
    gpus_per_node: int | None = None
    tasks_per_node: int | None = 1
    partition: str | None = None
    account: str | None = None
    sbatch_kwargs: Mapping[str, Any] | None = None


def cluster_key(tunnel: Any) -> str:
    """Return the identity of the cluster *tunnel* reaches, for reusing packaged code."""
    from nemo_run.core.tunnel.client import LocalTunnel

    if isinstance(tunnel, LocalTunnel):
        return "local"
    return (
        f"{tunnel.job_dir}:{tunnel.host}:{tunnel.user}:{tunnel.identity}:"
        f"{tunnel.shell}:{tunnel.pre_command}"
    )


@functools.lru_cache
def experiment_handles(
    expname: Any, ignore_finished: bool = True, ignore_exp_not_exists: bool = True
) -> list[str]:
    """Return the scheduler handles of an experiment's jobs, by title, ID or object.

    Finished jobs are left out unless *ignore_finished* is false. Status is read
    once per experiment, as it does not change while a submission waits on it.
    Experiments NeMo-Skills submitted, before NVFlow submitted its own, name
    NeMo-Skills classes, so reading them needs NeMo-Skills installed.
    """
    import nemo_run as run
    from torchx.specs.api import AppState

    unfinished = (AppState.RUNNING, AppState.PENDING, AppState.SUBMITTED, AppState.UNKNOWN)

    def handles(experiment: Any) -> list[str]:
        status = experiment.status(return_dict=True)
        assert status, f"No status found for experiment {experiment._id}"
        return [
            info["handle"]
            for info in status.values()
            if not ignore_finished or info["status"] in unfinished
        ]

    if isinstance(expname, run.Experiment):
        return handles(expname)
    try:
        return _saved_experiment_handles(expname, handles, ignore_exp_not_exists)
    except ModuleNotFoundError as error:
        if not _missing_nemo_skills(error):
            raise
        from nvflow.execution.deprecation import NEMO_SKILLS_ENVIRONMENT

        raise ModuleNotFoundError(
            f"Experiment {expname} was submitted through NeMo-Skills; reading it "
            f"{NEMO_SKILLS_ENVIRONMENT}",
            name="nemo_skills",
        ) from error


def _missing_nemo_skills(error: BaseException | None) -> bool:
    """Return whether *error*, or one it was raised while handling, is nemo_skills missing."""
    while error is not None:
        if isinstance(error, ModuleNotFoundError) and (error.name or "").partition(".")[0] == (
            "nemo_skills"
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def _saved_experiment_handles(
    expname: str, handles: Callable[[Any], list[str]], ignore_exp_not_exists: bool
) -> list[str]:
    import nemo_run as run

    try:
        with run.Experiment.from_title(expname) as experiment:
            return handles(experiment)
    except FileNotFoundError:
        try:
            with run.Experiment.from_id(expname) as experiment:
                return handles(experiment)
        except AssertionError:
            if ignore_exp_not_exists:
                LOG.warning("Experiment %s not found!", expname)
                return []
            raise ValueError(f"Experiment {expname} not found!") from None


def experiments_jobs(names: Sequence[str]) -> list[str]:
    """Return the unfinished jobs of the named experiments, warning about any without one."""
    jobs: list[str] = []
    for name in names:
        handles = experiment_handles(name)
        if not handles:
            LOG.warning(
                "No pending or running tasks found for experiment %s, cannot set dependencies.",
                name,
            )
        jobs.extend(handles)
    return jobs


def slurm_experiment(name: str, config: Mapping[str, Any]) -> Any:
    """Return a new experiment; use it as a context manager while adding tasks."""
    import nemo_run as run

    return run.Experiment(
        name,
        skip_status_at_exit=True,
        serialize_metadata_for_scripts=False,
        threadpool_workers=config.get("num_workers", 4),
    )


def add_slurm_task(
    exp: Any,
    *,
    cmd: str,
    task_name: str,
    cluster_config: Mapping[str, Any],
    container: str,
    log_dir: str | None,
    num_gpus: int | None = None,
    num_nodes: int = 1,
    tasks_per_node: int = 1,
    partition: str | None = None,
    account: str | None = None,
    with_ray: bool = False,
    ray_template: str | None = None,
    sbatch_kwargs: Mapping[str, Any] | None = None,
    installation_command: str | None = None,
    run_after: list[str] | None = None,
    task_dependencies: list[Any] | None = None,
    excluded_dependencies: Collection[str] = (),
    sandbox_port: int | None = None,
    reuse_code: bool = True,
    skip_hf_home_check: bool | None = None,
) -> Any:
    """Add one single-command task to *exp* and return its NeMo-Run job ID.

    A task without a GPU count gets one GPU unless the cluster has a
    ``cpu_partition``. With *with_ray*, the job starts a Ray cluster from
    *ray_template* first. Without *reuse_code*, this experiment's code replaces
    the copy later experiments link to. The job sees ``NEMO_SKILLS_SANDBOX_PORT``,
    *sandbox_port* or a random one.
    """
    import nemo_run as run

    from nvflow.integrations.nemo_run.executors import slurm_executor

    if len(task_name) > _MAX_TASK_NAME:
        cut = f"{task_name[:_MAX_TASK_NAME]}-name-cut"
        LOG.warning(
            "task_name '%s' is too long (%d). Truncated to '%s'", task_name, len(task_name), cut
        )
        task_name = cut
    dependencies = experiments_jobs(run_after or ())
    if num_gpus is None and not cluster_config.get("cpu_partition"):
        num_gpus = 1
    if sandbox_port is None:
        sandbox_port = random.randint(1024, 65535)
    check_hf_home(cluster_config, skip=skip_hf_home_check)
    environment: dict[str, Any] = {"NEMO_SKILLS_SANDBOX_PORT": sandbox_port}
    if with_ray:
        environment["GPUS_PER_NODE"] = str(num_gpus)
    executor = slurm_executor(
        cluster_config,
        container=container,
        nodes=num_nodes,
        tasks_per_node=tasks_per_node,
        gpus_per_node=num_gpus,
        job_name=task_name,
        log_dir=log_dir,
        partition=partition,
        account=account,
        dependencies=dependencies or None,
        excluded_dependencies=excluded_dependencies,
        sbatch_kwargs=sbatch_kwargs,
        overlap=not num_gpus,
        with_ray=with_ray,
        ray_template=ray_template,
        environment=environment,
    )
    _reuse_code([executor], cluster_config, reuse=reuse_code)
    return exp.add(
        run.Script(
            inline=install_once_per_job(cmd, installation_command),
            metadata={"use_with_ray_cluster": True} if with_ray else None,
        ),
        executor=executor,
        name="nemo-run",
        dependencies=task_dependencies or None,
    )


def add_slurm_job(
    exp: Any,
    *,
    groups: Sequence[SlurmGroup],
    cluster_config: Mapping[str, Any],
    log_dir: str | None,
    dependencies: list[Any] | None = None,
    after_jobs: list[str] | None = None,
    excluded_dependencies: Collection[str] = (),
) -> Any:
    """Add one job of *groups* to *exp* and return its NeMo-Run job ID.

    *dependencies* are jobs of *exp*; *after_jobs* are scheduler handles of other
    experiments' jobs. In a job of one group, the steps that span the group's
    nodes come first, so the allocation is the largest any step needs.
    """
    import nemo_run as run

    from nvflow.integrations.nemo_run.executors import slurm_executor

    if log_dir is None:
        raise ValueError(f"Job group {groups[0].name!r} must have a log folder")
    heterogeneous = len(groups) > 1
    entries = [(index, group, step) for index, group in enumerate(groups) for step in group.steps]
    if not heterogeneous:
        entries.sort(
            key=lambda entry: (0, -(entry[1].nodes or 1)) if entry[2].spans_group else (1, -1)
        )
    scripts = []
    executors: list[Any] = []
    for order, (index, group, step) in enumerate(entries):
        executor = slurm_executor(
            cluster_config,
            container=step.container,
            nodes=group.nodes if step.spans_group and group.nodes is not None else 1,
            tasks_per_node=group.tasks_per_node if group.tasks_per_node is not None else 1,
            gpus_per_node=group.gpus_per_node if group.gpus_per_node is not None else 0,
            job_name=group.name,
            log_dir=log_dir,
            partition=group.partition,
            account=group.account,
            dependencies=after_jobs if order == 0 else None,
            excluded_dependencies=excluded_dependencies,
            sbatch_kwargs=group.sbatch_kwargs,
            overlap=len(group.steps) > 1,
            het_group=index if heterogeneous else None,
            het_groups=len(groups),
        )
        if not heterogeneous and executors:
            executor.packager = executors[0].packager
        scripts.append(run.Script(inline=CODE_ON_PATH + step.command))
        executors.append(executor)
    if heterogeneous:
        executors[0].het_group_indices = [index for index, *_ in entries]
    else:
        _reuse_code(executors, cluster_config)
    single = not heterogeneous and len(scripts) == 1
    return exp.add(
        scripts[0] if single else scripts,
        executor=executors[0] if single else executors,
        name="nemo-run",
        dependencies=dependencies or None,
    )


def _reuse_code(executors: Sequence[Any], config: Mapping[str, Any], reuse: bool = True) -> None:
    """Link *executors* to the code the first experiment on this cluster packaged.

    Without *reuse*, forget that experiment, so the next one to run takes its place.
    """
    from nemo_run.core.execution.slurm import get_packaging_job_key

    tunnel = target_tunnel(config)
    if not reuse:
        CODE_REUSE.pop(cluster_key(tunnel), None)
        return
    reused = CODE_REUSE.get(cluster_key(tunnel))
    if reused is None:
        return
    packaging_jobs = reused.tunnels[tunnel.key].packaging_jobs
    key = get_packaging_job_key(reused._id, "nemo-run")
    if key not in packaging_jobs:
        LOG.warning("No packaged code to reuse from experiment %s", reused._title)
        return
    for executor in executors:
        executor.packager.symlink_from_remote_dir = packaging_jobs[key].dst_path


def check_hf_home(config: Mapping[str, Any], skip: bool | None = None) -> None:
    """Refuse a cluster whose HF_HOME is unset or unmounted, unless *skip* or the cluster says so."""
    from nvflow.integrations.nemo_run.executors import job_environment

    if skip is None:
        skip = config.get("skip_hf_home_check", False)
    if config.get("executor") != "none" and not skip:
        _check_hf_home(config, job_environment(config))


def _check_hf_home(config: Mapping[str, Any], environment: Mapping[str, str]) -> None:
    if "HF_HOME" not in environment:
        names = [str(entry).split("=", 1)[0] for entry in config.get("env_vars", [])]
        raise RuntimeError(
            "Invalid cluster_config: HF_HOME is missing from env_vars while "
            "skip_hf_home_check=False.\n"
            f"Variables in env_vars: {names}\n"
            "Please add a new variable: HF_HOME=/mounted/path/to/your/hf_home"
        )
    if not is_mounted_path(config, environment["HF_HOME"]):
        raise RuntimeError(
            f"Invalid cluster_config: HF_HOME={environment['HF_HOME']} is not a mounted path."
        )


def mounted_log_dir(
    config: Mapping[str, Any], log_dir: str | None, *, create: bool = False
) -> str | None:
    """Return *log_dir*, a container or cluster path, as jobs see it.

    The folder must be mounted; with *create*, it is made on the cluster and must
    exist there afterwards.
    """
    if log_dir and not create and config["executor"] != "none":
        if not is_mounted_path(config, log_dir):
            raise ValueError(f"The path '{log_dir}' is not mounted. Check cluster config.")
    mounted = container_path(config, log_dir) if log_dir else log_dir
    if create:
        if log_dir:
            create_cluster_directories(config, [log_dir])
        check_remote_mount_directories([] if mounted is None else [mounted], dict(config))
    return mounted


def run_slurm_experiment(exp: Any, config: Mapping[str, Any]) -> None:
    """Check the mount sources exist, submit *exp*, and keep it for later code reuse.

    ``NVFLOW_DISABLE_MOUNT_CHECK`` set to 1, true or yes reports missing mount sources
    without stopping the submission; until NeMo-Skills is removed,
    ``NEMO_SKILLS_DISABLE_MOUNT_CHECK`` does too.
    """
    from nvflow.integrations.nemo_run.executors import patch_heterogeneous_dependencies

    patch_heterogeneous_dependencies()
    if "mounts" in config:
        sources = [mount.split(":")[0] for mount in cluster_mounts(config)]
        switch = os.environ.get("NVFLOW_DISABLE_MOUNT_CHECK") or os.environ.get(
            "NEMO_SKILLS_DISABLE_MOUNT_CHECK", "False"
        )
        stop = switch.lower() not in {"1", "true", "yes"}
        check_remote_mount_directories(sources, dict(config), exit_on_failure=stop)
    exp.run(detach=True, sequential=False)
    CODE_REUSE.setdefault(cluster_key(target_tunnel(config)), exp)


__all__ = [
    "CODE_ON_PATH",
    "CODE_REUSE",
    "SlurmGroup",
    "SlurmStep",
    "add_slurm_job",
    "add_slurm_task",
    "check_hf_home",
    "cluster_key",
    "experiment_handles",
    "experiments_jobs",
    "mounted_log_dir",
    "run_slurm_experiment",
    "slurm_experiment",
]
