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
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/server.py and
# nemo_skills/pipeline/utils/scripts/: Copyright (c) 2025, NVIDIA CORPORATION.
# Licensed under the Apache License, Version 2.0.
"""A model server NVFlow starts in a job, and the command that starts it.

The command keeps the shape NeMo-Skills gave it, so planned and submitted jobs
are unchanged, but the server runs NVFlow's launcher.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from nvflow.cluster.paths import CONTAINER_CODE_DIR
from nvflow.core.vllm_multi_node import LAUNCHER_MODULE

SERVER_TYPES = ("vllm", "sglang", "generic")
"""``generic`` runs a given entrypoint with the launcher's arguments."""

_RAY_PORTS = (
    "--node-manager-port=12345 "
    "--object-manager-port=12346 "
    "--dashboard-port=8265 "
    "--dashboard-agent-grpc-port=12347 "
    "--runtime-env-agent-port=12349 "
    "--metrics-export-port=12350 "
    "--min-worker-port=14349 "
    "--max-worker-port=18349 "
)


@dataclass(kw_only=True)
class ModelServer:
    """A model server one job starts; builders may wrap its command.

    Without a *port* the server takes a random one; a job's planner usually
    replaces it with one the server picks when it starts.
    """

    server_type: str
    model_path: str
    num_gpus: int = 8
    num_nodes: int = 1
    server_args: str = ""
    server_entrypoint: str | None = None
    port: int = field(default_factory=lambda: random.randint(1024, 65535))
    # How a client knows the server is up, e.g. ``files:<host file>,<port file>``.
    nvflow_readiness: str | None = None
    # The heterogeneous group the server runs in, set once its job's groups are placed.
    het_group_index: int | None = field(default=None, init=False, repr=False)
    inline: str = field(init=False)

    def __post_init__(self) -> None:
        self.inline = server_command(
            self.server_type,
            model_path=self.model_path,
            num_gpus=self.num_gpus,
            num_nodes=self.num_nodes,
            port=self.port,
            server_args=self.server_args,
            server_entrypoint=self.server_entrypoint,
        )

    def set_inline(self, command: str) -> None:
        self.inline = command

    def hostname_ref(self) -> str:
        """Return the shell reference to the node the server runs on, for its clients."""
        if self.het_group_index is None:
            return "${SLURM_MASTER_NODE:-127.0.0.1}"
        return f"${{SLURM_MASTER_NODE_HET_GROUP_{self.het_group_index}:-localhost}}"


def server_command(
    server_type: str,
    *,
    model_path: str,
    num_gpus: int,
    num_nodes: int,
    port: int,
    server_args: str = "",
    server_entrypoint: str | None = None,
) -> str:
    """Return the command that starts a server; a multi-node vLLM starts a Ray cluster first."""
    if server_type in {"vllm", "sglang"}:
        entrypoint = server_entrypoint or f"-m {LAUNCHER_MODULE} --server-type {server_type}"
        start = (
            f"python3 {entrypoint} "
            f"    --model {model_path} "
            f"    --num_gpus {num_gpus} "
            f"    --num_nodes {num_nodes} "
            f"    --port {port} "
        )
        if server_type == "sglang":
            multinode = (
                " --dist_init_addr $SLURM_MASTER_NODE --node_rank $SLURM_PROCID "
                if num_nodes > 1
                else ""
            )
            start += f"    {multinode} "
        start += f"    {server_args} "
        if server_type == "vllm" and num_nodes > 1:
            start = _with_ray_cluster(start)
    elif server_type == "generic":
        if not server_entrypoint:
            raise ValueError("A 'generic' server needs a server_entrypoint")
        start = (
            f"{server_entrypoint} "
            f"    --model {model_path} "
            f"    --num_gpus {num_gpus} "
            f"    --num_nodes {num_nodes} "
            f"    --port {port} "
            f"    {server_args} "
        )
    else:
        raise ValueError(f"NVFlow serves {', '.join(SERVER_TYPES)} models, not {server_type!r}")
    return (
        f"nvidia-smi && cd {CONTAINER_CODE_DIR} && "
        f"export PYTHONPATH=$PYTHONPATH:{CONTAINER_CODE_DIR} && {start} "
    )


def _with_ray_cluster(start: str) -> str:
    """Start a Ray cluster across the job's nodes, then *start* on the first."""
    worker = (
        "    echo 'Starting worker node' && "
        '    echo "Connecting to head node at $SLURM_MASTER_NODE" && '
        "    ray start "
        "        --block "
        "        --address=$SLURM_MASTER_NODE:6379 "
        f"       {_RAY_PORTS} ;"
    )
    return (
        'if [ "${SLURM_PROCID:-0}" = 0 ]; then '
        "    echo 'Starting head node' && "
        "    export RAY_raylet_start_wait_time_s=120 && "
        "    ray start "
        "        --head "
        "        --port=6379 "
        f"       {_RAY_PORTS} && "
        f"   {start} ; "
        "else "
        "    export RAY_raylet_start_wait_time_s=120 && "
        f"   {worker} "
        "fi"
    )


__all__ = ["SERVER_TYPES", "ModelServer", "server_command"]
