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
"""Run commands on a cluster's login node through NeMo-Run tunnels.

A configuration with ``ssh_tunnel`` reaches the cluster through one cached SSH
tunnel per distinct block, so the remote commands of a process share one
connection. Without it the launcher is on the cluster and runs them locally.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any


def launcher_is_remote(config: Mapping[str, Any]) -> bool:
    """Return whether the cluster is reached through ``ssh_tunnel``."""
    return "ssh_tunnel" in config


def target_tunnel(config: Mapping[str, Any]) -> Any:
    """Return the tunnel that runs commands on the cluster of *config*."""
    if not launcher_is_remote(config):
        from nemo_run.core.tunnel.client import LocalTunnel

        return LocalTunnel(job_dir="")
    return cached_ssh_tunnel(**config["ssh_tunnel"])


def cached_ssh_tunnel(
    job_dir: str,
    host: str,
    user: str,
    port: int | None = None,
    identity: str | None = None,
    shell: str | None = None,
    pre_command: str | None = None,
) -> Any:
    """Return the one tunnel for these ``ssh_tunnel`` settings; it connects on first use."""
    return _cached_ssh_tunnel(job_dir, host, user, port, identity, shell, pre_command)


@functools.lru_cache
def _cached_ssh_tunnel(
    job_dir: str,
    host: str,
    user: str,
    port: int | None,
    identity: str | None,
    shell: str | None,
    pre_command: str | None,
) -> Any:
    return ssh_tunnel(
        host=host,
        user=user,
        job_dir=job_dir,
        port=port,
        identity=identity,
        shell=shell,
        pre_command=pre_command,
    )


def clear_tunnel_cache() -> None:
    """Forget cached tunnels, so the next use of each builds a new one."""
    _cached_ssh_tunnel.cache_clear()


def ssh_tunnel(
    *,
    host: str,
    user: str,
    job_dir: str,
    port: int | None = None,
    identity: str | None = None,
    shell: str | None = None,
    pre_command: str | None = None,
) -> Any:
    """Build a NeMo-Run SSH tunnel; it connects on first use."""
    from nemo_run.core.tunnel.client import SSHTunnel

    options: dict[str, Any] = {
        "host": host,
        "user": user,
        "identity": identity,
        "shell": shell,
        "pre_command": pre_command,
        "job_dir": job_dir,
    }
    if port is not None:
        options["port"] = port
    return SSHTunnel(**options)


__all__ = [
    "cached_ssh_tunnel",
    "clear_tunnel_cache",
    "launcher_is_remote",
    "ssh_tunnel",
    "target_tunnel",
]
