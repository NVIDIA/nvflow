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
"""Colocate a generation worker with a native vLLM service."""

from __future__ import annotations

import shlex
from dataclasses import replace

from nvflow.core.vllm_multi_node import MP_NODE_ARGS, VLLM_LAUNCHER, backend_in_args
from nvflow.execution import CommandPlan, ResourceRequest, TaskPlan
from nvflow.integrations.model_servers.health import (
    HEALTH_CHECK_CURL,
    HEALTH_CHECK_STARTUP_POLL_SECONDS,
    JUDGE_STARTUP_LIMIT_SECONDS,
)
from nvflow.integrations.model_servers.spec import ModelServer


def with_vllm_server(
    task: TaskPlan,
    *,
    model_path: str,
    gpus_per_node: int,
    nodes: int,
    args: str,
    container: str,
    partition: str | None,
    port: int,
) -> TaskPlan:
    """Serve across the allocation and run one plan_run_cmd worker on its first node."""
    [worker] = task.commands
    # As in Gym, MP launches once per node instead of starting a Ray head.
    mp = nodes > 1 and backend_in_args(args) == "mp"
    model = ModelServer(
        server_type="generic" if mp else "vllm",
        server_entrypoint=VLLM_LAUNCHER if mp else None,
        model_path=shlex.quote(model_path),
        num_gpus=gpus_per_node,
        num_nodes=nodes,
        server_args=f"{args} {MP_NODE_ARGS}" if mp else args,
        port=port,
    )
    health = f"http://{model.hostname_ref()}:{port}/health"
    # Slurm starts both steps concurrently, so the client gates its own startup.
    wait = (
        f"deadline=$((SECONDS + {JUDGE_STARTUP_LIMIT_SECONDS}))\n"
        f'until {HEALTH_CHECK_CURL} "{health}" >/dev/null; do\n'
        '  if (( SECONDS >= deadline )); then echo "vLLM startup timed out" >&2; exit 1; fi\n'
        f"  sleep {HEALTH_CHECK_STARTUP_POLL_SECONDS}\n"
        "done"
    )
    return replace(
        task,
        operation="command_groups",
        commands=(
            CommandPlan(
                command=model.inline,
                container=container,
                runtime_role=container,
                role="vllm",
                group=task.name,
                kind="service",
                readiness=health,
            ),
            replace(worker, group=task.name, command=f"{wait}\n{worker.command}"),
        ),
        resources=(
            ResourceRequest(
                role=task.name,
                nodes=nodes,
                gpus_per_node=gpus_per_node,
                partition=partition,
                exclusive=True,
            ),
        ),
        parameters={
            "experiment_name": task.name,
            "group_log_dirs": {task.name: task.parameters["log_dir"]},
            "sbatch_kwargs": task.parameters.get("sbatch_kwargs"),
        },
    )
