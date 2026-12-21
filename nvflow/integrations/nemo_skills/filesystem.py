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
"""Compatibility imports; the target filesystem moved to :mod:`nvflow.cluster.files`."""

from __future__ import annotations

from nvflow.cluster.access import launcher_is_remote
from nvflow.cluster.files import (
    ClusterFilesystem,
    LazyTargetFilesystem,
    check_remote_mount_directories,
    lazy_target_filesystem,
    remote_batch_exists,
    submission_tunnel_scope,
    target_filesystem,
)
from nvflow.cluster.paths import CONTAINER_CODE_DIR

NemoSkillsTargetFilesystem = ClusterFilesystem
LauncherFS = ClusterFilesystem

__all__ = [
    "CONTAINER_CODE_DIR",
    "LauncherFS",
    "LazyTargetFilesystem",
    "NemoSkillsTargetFilesystem",
    "check_remote_mount_directories",
    "launcher_is_remote",
    "lazy_target_filesystem",
    "remote_batch_exists",
    "submission_tunnel_scope",
    "target_filesystem",
]
