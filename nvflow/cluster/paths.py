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
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/mounts.py:
# Copyright (c) 2025, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.
"""Map the paths jobs see in their containers to the cluster paths mounted there.

Mounts match by string prefix, as they did in NeMo-Skills, and the packaged code
folder is always mounted at the same path.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

CONTAINER_CODE_DIR = "/nemo_run/code"
"""Packaged source snapshot inside Slurm containers."""

_CODE_MOUNT = f"{CONTAINER_CODE_DIR}:{CONTAINER_CODE_DIR}"


def cluster_mounts(config: Mapping[str, Any]) -> list[str]:
    """Return the configured ``source:destination`` mounts with variables resolved.

    ``$VAR`` and ``${VAR}`` expand anywhere; a whole side written ``{VAR}`` is
    replaced by that variable, which must be set.
    """
    return [_resolved_mount(mount) for mount in config.get("mounts", [])]


def _resolved_mount(mount: str) -> str:
    if ":" not in mount:
        raise ValueError(
            f"Invalid mount format: {mount}. The mount path must be separated by a colon."
        )
    if "$" in mount:
        mount = os.path.expandvars(mount)
    parts = mount.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid mount format: {mount}. Expected src:dst.")
    source, destination = parts
    if not source or not destination:
        raise ValueError(
            f"Invalid mount format: {mount}. Source and target paths must not be empty."
        )
    return f"{_braced_variable(source)}:{_braced_variable(destination)}"


def _braced_variable(path: str) -> str:
    if not (path[0] == "{" and path[-1] == "}"):
        return path
    name = path[1:-1]
    if name not in os.environ:
        raise ValueError(
            f"Required environment variable {name} not found in env variables passed in "
            "cluster configs."
        )
    return os.environ[name]


def is_mounted_path(config: Mapping[str, Any], path: str) -> bool:
    """Return whether *path* lies below a mount's destination."""
    return any(
        path.startswith(mount.split(":")[1]) for mount in [*cluster_mounts(config), _CODE_MOUNT]
    )


def cluster_path(config: Mapping[str, Any], path: str | None) -> str | None:
    """Return the cluster path that the container *path* is mounted from.

    A path below a mount's source is a cluster path already and returns unchanged.
    Without containers (executor ``none``) paths are the same on both sides.
    """
    if config["executor"] == "none" or path is None:
        return path
    mounts = [*cluster_mounts(config), _CODE_MOUNT]
    for mount in mounts:
        source, destination = mount.split(":")
        if path.startswith(destination):
            return source + path[len(destination) :]
        if path.startswith(source):
            return path
    raise ValueError(
        f"Could not find a mount path for the file path `{path}`. Check cluster config. "
        f"Below paths are mounted: \n{mounts}"
    )


def container_path(config: Mapping[str, Any], path: str | None) -> str | None:
    """Return the container path that the cluster *path* is mounted at.

    A path below a mount's destination is a container path already and returns
    unchanged. Without containers (executor ``none``) paths are the same on both sides.
    """
    if config["executor"] == "none" or path is None:
        return path
    mounts = [*cluster_mounts(config), _CODE_MOUNT]
    for mount in mounts:
        source, destination = mount.split(":")
        source = source.rstrip("/")
        if path.startswith(source):
            return os.path.join(destination, path[len(source) :].lstrip("/"))
        if path.startswith(destination):
            return path
    raise ValueError(
        f"Could not find a mount path for the file path `{path}`. Check cluster config. "
        f"Below paths are mounted: \n{mounts}"
    )


__all__ = [
    "CONTAINER_CODE_DIR",
    "cluster_mounts",
    "cluster_path",
    "container_path",
    "is_mounted_path",
]
