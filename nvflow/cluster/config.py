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
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/cluster.py:
# Copyright (c) 2025, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.
"""Load a named cluster configuration.

The search order, the ``ssh_tunnel`` resolution and the job-folder checks are the
ones NeMo-Skills applied, so existing cluster files load unchanged. A file that
would fail at its first use fails here instead, naming the key.
"""

from __future__ import annotations

import difflib
import os
import re
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from nvflow.cluster.time_limits import DEFAULT_TIME_LIMIT

TARGET_CONFIG_DIR_ENV = "NVFLOW_CONFIG_DIR"
"""NVFlow's folder of named cluster configurations."""

LEGACY_CONFIG_DIR_ENV = "NEMO_SKILLS_CONFIG_DIR"
"""The NeMo-Skills folder setting, honoured after NVFlow's own."""

SSH_TUNNEL_KEYS = ("host", "user", "port", "identity", "shell", "pre_command", "job_dir")

# Jobs receive container images and mounts quoted, so a variable the launcher
# leaves unexpanded, or a `~`, would reach the cluster literally.
_UNSET_VARIABLE = re.compile(r"\$\{?(\w+)")

# Every top-level key NVFlow or the NeMo-Skills code it still submits through reads.
KNOWN_KEYS = frozenset(
    {
        "account",
        "containers",
        "cpu_partition",
        "default_num_cpus",
        "default_timeout",
        "dependency_type",
        "disable_gpus_per_node",
        "env_vars",
        "executor",
        "extra_sandbox_args",
        "extra_sbatch_args",
        "gpus_per_node",
        "job_dir",
        "job_name_prefix",
        "jobs",
        "mail_type",
        "mail_user",
        "mounts",
        "num_workers",
        "partition",
        "ray",
        "ray_template",
        "required_env_vars",
        "skip_hf_home_check",
        "ssh_tunnel",
        "timeouts",
    }
)


def load_target_config(target: str, *, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load the named cluster configuration.

    The file is ``<target>.yaml`` in *config_dir*, else in ``NVFLOW_CONFIG_DIR``,
    else in ``NEMO_SKILLS_CONFIG_DIR``, else in ``cluster_configs`` below the
    working directory.
    """
    directory = (
        config_dir or os.environ.get(TARGET_CONFIG_DIR_ENV) or os.environ.get(LEGACY_CONFIG_DIR_ENV)
    )
    if directory:
        return read_cluster_config(Path(directory).expanduser() / f"{target}.yaml")
    local = Path.cwd() / "cluster_configs" / f"{target}.yaml"
    if local.exists():
        return read_cluster_config(local)
    raise ValueError(f"Cluster config {target} not found in any of the supported folders.")


def read_cluster_config(path: Path) -> dict[str, Any]:
    """Read one cluster configuration, resolving ``ssh_tunnel`` and checking job folders.

    A Slurm configuration without ``ssh_tunnel`` runs on the cluster, so its
    ``job_dir`` becomes NeMo-Run's home for experiment records.
    """
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Cluster config {path} must contain a YAML mapping")
    if "executor" not in config:
        raise ValueError(f"Cluster config {path} must set executor")
    if "ssh_tunnel" in config:
        tunnel = config["ssh_tunnel"]
        if not isinstance(tunnel, dict):
            raise ValueError(f"ssh_tunnel in {path} must be a mapping")
        unknown = sorted(str(key) for key in tunnel if key not in SSH_TUNNEL_KEYS)
        if unknown:
            raise ValueError(
                f"ssh_tunnel in {path} has unsupported keys {', '.join(unknown)}; "
                f"supported keys are {', '.join(SSH_TUNNEL_KEYS)}"
            )
        _resolve_ssh_tunnel(tunnel)
        for key in ("host", "user"):
            if not tunnel.get(key):
                raise ValueError(f"ssh_tunnel.{key} must be set in {path}")
        if "job_dir" not in tunnel:
            raise ValueError("job_dir must be provided in the ssh_tunnel config.")
        if not Path(tunnel["job_dir"]).is_absolute():
            raise ValueError("job_dir in ssh_tunnel must be an absolute path.")
    if config["executor"] == "slurm" and "ssh_tunnel" not in config:
        if "job_dir" not in config:
            raise ValueError(
                "job_dir must be provided in the cluster config if ssh_tunnel is not provided."
            )
        if not Path(config["job_dir"]).is_absolute():
            raise ValueError("job_dir must be an absolute path.")
        _set_nemorun_home(config["job_dir"])
    _resolve_job_values(config)
    return config


def _resolve_job_values(config: dict[str, Any]) -> None:
    """Expand launcher variables in container images, and check mounts the same way."""
    containers = config.get("containers")
    if isinstance(containers, dict):
        for role, image in containers.items():
            if isinstance(image, str):
                containers[role] = _launcher_value(f"containers.{role}", image)
    for index, mount in enumerate(config.get("mounts") or []):
        if isinstance(mount, str):
            _launcher_value(f"mounts[{index}]", mount)


def _launcher_value(key: str, value: str) -> str:
    expanded = os.path.expandvars(value) if "$" in value else value
    unset = sorted(set(_UNSET_VARIABLE.findall(expanded)))
    if unset:
        names = ", ".join(f"${name}" for name in unset)
        raise ValueError(
            f"{key} uses {names}, which the launcher does not set; jobs receive it quoted, "
            "so the cluster cannot expand it either"
        )
    if expanded.startswith("~") or ":~" in expanded:
        raise ValueError(f"{key} starts a path with '~', which jobs would receive unexpanded")
    return expanded


def _resolve_ssh_tunnel(tunnel: dict[str, Any]) -> None:
    """Fill ``user: null`` from ``$USER`` and expand variables in user, job_dir and identity."""
    for key in ("user", "job_dir", "identity"):
        if key not in tunnel:
            continue
        value = tunnel[key]
        if value is None and key == "user":
            if "USER" not in os.environ:
                raise ValueError("ssh_tunnel.user is empty and USER is not set")
            tunnel[key] = os.environ["USER"]
        elif isinstance(value, str) and "$" in value:
            tunnel[key] = os.path.expandvars(value)
    if "$" in (tunnel.get("identity") or ""):
        raise ValueError(
            "SSH identity cannot be resolved from environment variables. "
            "Please provide a valid path to the identity file."
        )


def _set_nemorun_home(job_dir: str) -> None:
    from nemo_run.config import set_nemorun_home

    set_nemorun_home(job_dir)


@contextmanager
def bind_target_config(
    config_path: Path,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> Iterator[None]:
    """Make one preflighted configuration's folder the one loaded by target name."""
    environment = os.environ if environ is None else environ
    previous = environment.get(LEGACY_CONFIG_DIR_ENV)
    environment[LEGACY_CONFIG_DIR_ENV] = str(config_path.resolve().parent)
    try:
        yield
    finally:
        if previous is None:
            environment.pop(LEGACY_CONFIG_DIR_ENV, None)
        else:
            environment[LEGACY_CONFIG_DIR_ENV] = previous


def cluster_config_warnings(
    config: Mapping[str, Any],
    partitions: Iterable[str],
) -> list[str]:
    """Return what likely misconfigures jobs on *partitions* without stopping them."""
    messages = []
    timeouts = config.get("timeouts") or {}
    if "default_timeout" not in config and isinstance(timeouts, Mapping):
        for partition in sorted(set(partitions) - set(timeouts)):
            messages.append(
                f"timeouts has no entry for partition {partition!r}, so its jobs request "
                f"{DEFAULT_TIME_LIMIT}; Slurm rejects or holds them where the partition "
                "allows less. Add the partition's limit under timeouts."
            )
    for key in config:
        if key in KNOWN_KEYS:
            continue
        match = difflib.get_close_matches(str(key), KNOWN_KEYS, n=1, cutoff=0.8)
        if match:
            messages.append(f"Cluster config key {key!r} is not used; did you mean {match[0]!r}?")
    return messages


def portable_cluster_config(*, gpus_per_node: int = 8) -> dict[str, Any]:
    """Return scheduler-free aliases used only while building exact commands."""
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be positive")
    roles = (
        "nemo-gym",
        "nemo-rl",
        "nemo-skills",
        "nvflow",
        "sglang",
        "vllm",
    )
    return {
        "executor": "none",
        "gpus_per_node": gpus_per_node,
        "mounts": ["/:/"],
        "containers": {role: role for role in roles},
    }


__all__ = [
    "KNOWN_KEYS",
    "LEGACY_CONFIG_DIR_ENV",
    "SSH_TUNNEL_KEYS",
    "TARGET_CONFIG_DIR_ENV",
    "bind_target_config",
    "cluster_config_warnings",
    "load_target_config",
    "portable_cluster_config",
    "read_cluster_config",
]
