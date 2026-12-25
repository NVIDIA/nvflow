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
"""An operator's cluster as the launcher reaches it, for either execution engine.

Cluster configuration, the tunnel commands run through, the mapping from
container paths to cluster paths, job time limits and the files jobs see. The
package imports neither engine nor NeMo-Skills; NeMo-Run loads only when a
tunnel is built.
"""

from nvflow.cluster.access import launcher_is_remote, target_tunnel
from nvflow.cluster.config import (
    bind_target_config,
    cluster_config_warnings,
    load_target_config,
)
from nvflow.cluster.files import (
    ClusterFilesystem,
    LazyTargetFilesystem,
    lazy_target_filesystem,
    target_filesystem,
)
from nvflow.cluster.paths import CONTAINER_CODE_DIR, cluster_path, is_mounted_path
from nvflow.cluster.time_limits import nemo_rl_time_limit, slurm_time_limit

__all__ = [
    "CONTAINER_CODE_DIR",
    "ClusterFilesystem",
    "LazyTargetFilesystem",
    "bind_target_config",
    "cluster_config_warnings",
    "cluster_path",
    "is_mounted_path",
    "launcher_is_remote",
    "lazy_target_filesystem",
    "load_target_config",
    "nemo_rl_time_limit",
    "slurm_time_limit",
    "target_filesystem",
    "target_tunnel",
]
