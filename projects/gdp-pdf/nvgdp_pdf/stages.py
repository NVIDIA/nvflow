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

"""Stages that run one project worker as a single job.

WorkerStage        a CPU job: the worker calls hosted endpoints or no model at all.
ServedWorkerStage  the worker beside a vLLM server on the job's GPUs, for the author and the teacher.
RLTrainingStage    one job whose nodes form a Ray cluster, some training and the rest serving rollouts,
                   running a NeMo-RL entry point with a config of this project (GRPO).

The worker is a module of this project, called with named arguments. A job is finished when the worker has
written its completion file.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import OmegaConf

from nvflow.core.vllm_multi_node import MP_NODE_ARGS, VLLM_LAUNCHER, backend_in_args
from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd
from nvflow.integrations.model_servers.health import (
    HEALTH_CHECK_CURL,
    HEALTH_CHECK_STARTUP_POLL_SECONDS,
    JUDGE_STARTUP_LIMIT_SECONDS,
)
from nvflow.integrations.model_servers.spec import ModelServer

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan, TaskPlan

REQUIRED = ("worker", "output_dir")
SERVER_KEYS = {"model", "gpus", "nodes", "args", "container", "partition"}


def plain(value: Any) -> Any:
    """A stage config as plain mappings and lists, with interpolations resolved."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    return value


class WorkerStage(PlannedExecutionStage):
    """Run `python3 -m <worker> --name value ...` in a CPU job.

    Options: `worker` (module), `arguments` (a mapping passed as `--name value`; a mapping or list value is
    passed as JSON), `output_dir`, `shards` (when set, that many jobs: each gets `--shard <i> --shards <n>`
    and its own folder `<output_dir>/shard-<i>`), `setup` (a shell command run first, such as an export),
    `container` (default nemo-gym), `cpus_per_task`, `memory`, `time`, `qos`.

    A job that is submitted again must find its finished work: the worker skips what it has already written.
    """

    def validate_config(self, config: dict[str, Any]) -> None:
        for field in REQUIRED:
            if not isinstance(config.get(field), str) or not config[field]:
                raise ValueError(f"'{field}' must be a non-empty string")
        if not isinstance(config.get("arguments"), Mapping) or not config["arguments"]:
            raise ValueError("'arguments' must be a mapping of the worker's arguments")
        shards = config.get("shards")
        if shards is not None and (type(shards) is not int or shards < 1):
            raise ValueError("'shards' must be a positive integer")

    @staticmethod
    def command(config: dict[str, Any], extra: Mapping[str, Any] | None = None) -> str:
        flags = {
            key: json.dumps(value, sort_keys=True)
            if isinstance(value, Mapping | list | tuple)
            else str(value)
            for key, value in {**config["arguments"], **(extra or {})}.items()
        }
        command = build_python_cmd(str(config["worker"]), **flags)
        setup = str(config.get("setup") or "").strip()
        if config.get("container", "nemo-gym") == "nemo-gym":
            # Enroot need not preserve the image's PATH. A stage's own setup can
            # still select a more specific environment (e.g. the PDF renderer).
            setup = " && ".join(filter(None, ["export PATH=/opt/nemo_gym_venv/bin:$PATH", setup]))
        return f"{setup} && {command}" if setup else command

    def parameters(self, context: PlanningContext) -> dict[str, Any]:
        config = dict(context.config)
        output_dir = str(config["output_dir"]).rstrip("/")
        sbatch = {
            key: config[name]
            for key, name in (
                ("cpus_per_task", "cpus_per_task"),
                ("mem", "memory"),
                ("time", "time"),
                ("qos", "qos"),
            )
            if config.get(name)
        }
        return {
            "cluster": context.target.cluster,
            "container": str(config.get("container") or "nemo-gym"),
            "log_dir": f"{output_dir}/logs",
            "output_dir": output_dir,
            "expname": context.expname,
            "run_after": list(context.run_after) or None,
            "sbatch_kwargs": sbatch or None,
        }

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import StagePlan, plan_run_cmd

        config = plain(context.config)
        self.validate_config(config)
        shards = config.get("shards")
        tasks = []
        for index in range(shards or 1):
            parameters, extra = self.parameters(context), {}
            if shards is not None:  # one job per shard, each in its own folder
                extra = {"shard": index, "shards": shards}
                parameters["output_dir"] = f"{parameters['output_dir']}/shard-{index}"
                parameters["log_dir"] = f"{parameters['output_dir']}/logs"
                parameters["expname"] = f"{context.expname}-shard-{index}"
            done = f"{parameters['output_dir']}/completion.json"
            with declare_task_outputs(ArtifactDeclaration("completion", done)):
                task = plan_run_cmd(context, self.command(config, extra), **parameters).tasks[0]
            tasks.append(replace(task, task_id=f"{context.stage}.{index}"))
        return StagePlan(stage=context.stage, tasks=tuple(tasks))


class ServedWorkerStage(WorkerStage):
    """The worker beside a vLLM server that this job starts on its own GPUs.

    `server`: `model` (path of the weights inside the job), `gpus` (per node), `nodes` (default 1), `args`
    (extra vLLM arguments, such as the served model name and the context length) and optionally `container`
    (an image path; default: the cluster config's `vllm` image). The server listens on port 5000 of the job's
    first node, where the worker's runtimes expect it. `partition` names the GPU partition; set it when the
    cluster config also has a `cpu_partition`, so that the job is not placed there.
    """

    def validate_config(self, config: dict[str, Any]) -> None:
        super().validate_config(config)
        server = config.get("server")
        if not isinstance(server, dict) or not server.get("model") or not server.get("gpus"):
            raise ValueError("'server' needs at least 'model' and 'gpus'")
        unknown = sorted(set(server) - SERVER_KEYS)
        if unknown:
            raise ValueError(f"Unknown 'server' options: {', '.join(unknown)}")

    def plan(self, context: PlanningContext) -> StagePlan:
        workers = super().plan(context)
        server = plain(context.config["server"])
        nodes = int(server.get("nodes") or 1)
        args = str(server.get("args") or "")
        mp = nodes > 1 and backend_in_args(args) == "mp"
        # As in Gym, the MP launcher runs once per node, not under a Ray head.
        model = ModelServer(
            server_type="generic" if mp else "vllm",
            server_entrypoint=VLLM_LAUNCHER if mp else None,
            model_path=shlex.quote(str(server["model"])),
            num_gpus=int(server["gpus"]),
            num_nodes=nodes,
            server_args=f"{args} {MP_NODE_ARGS}" if mp else args,
            port=5000,
        )
        return replace(
            workers,
            tasks=tuple(self._with_server(task, server, model) for task in workers.tasks),
        )

    @staticmethod
    def _with_server(task: TaskPlan, server: dict[str, Any], model: ModelServer) -> TaskPlan:
        from nvflow.execution import CommandPlan, ResourceRequest

        [worker] = task.commands
        image = str(server.get("container") or "vllm")
        health = f"http://{model.hostname_ref()}:{model.port}/health"
        wait = (
            f"deadline=$((SECONDS + {JUDGE_STARTUP_LIMIT_SECONDS}))\n"
            f'until {HEALTH_CHECK_CURL} "{health}" >/dev/null; do\n'
            '  if (( SECONDS >= deadline )); then echo "vLLM startup timed out" >&2; exit 1; fi\n'
            f"  sleep {HEALTH_CHECK_STARTUP_POLL_SECONDS}\n"
            "done"
        )
        # The service spans the allocation; only the first node runs the worker.
        return replace(
            task,
            operation="command_groups",
            commands=(
                CommandPlan(
                    command=model.inline,
                    container=image,
                    runtime_role=image,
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
                    nodes=model.num_nodes,
                    gpus_per_node=model.num_gpus,
                    partition=server.get("partition"),
                    exclusive=True,
                ),
            ),
            parameters={
                "experiment_name": task.name,
                "group_log_dirs": {task.name: task.parameters["log_dir"]},
                "sbatch_kwargs": task.parameters["sbatch_kwargs"],
            },
        )


ENTRYPOINT = "examples/run_grpo_single_controller.py"


def render(value: Any) -> str:
    """One value in the form NeMo-RL's command-line overrides parse."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Sequence) and not isinstance(value, str):
        return "[" + ",".join(render(item) for item in value) + "]"
    return str(value)


def override_words(tree: Mapping[str, Any], prefix: str = "", sign: str = "++") -> Iterator[str]:
    """`grpo: {max_num_steps: 2}` becomes `++grpo.max_num_steps=2`: set the key, adding it when absent."""
    for key, value in tree.items():
        if isinstance(value, Mapping):
            yield from override_words(value, f"{prefix}{key}.", sign)
        else:
            yield f"{sign}{prefix}{key}={render(value)}"


class RLTrainingStage(PlannedExecutionStage):
    """Run a NeMo-RL trainer on `total_gpus`, of which `rollout_gpus` serve the rollouts.

    Options: `config` (the NeMo-RL config file, a project:// path), `overrides` (a mapping appended to the
    command as `++key=value`, nested keys joined with dots), `total_gpus`, `rollout_gpus` (both whole
    nodes; the stage passes the node counts to NeMo-RL), `output_dir`, `container` (image key, default
    nemo-rl), `source_dir` (the NeMo-RL checkout inside the image, default /opt/nemo-rl), `python`
    (the trainer's interpreter, default /opt/nemo_rl_venv/bin/python), `entrypoint` (a script inside the
    checkout, default examples/run_grpo_single_controller.py), `setup` (a shell command run first),
    `dependent_jobs` (jobs queued behind the first; each resumes from the last save), `partition`.
    The job's time limit is the partition's; the save deadline NVFlow derives from it is passed on.
    """

    def validate_config(self, config: dict[str, Any]) -> None:
        for field in ("config", "output_dir"):
            if not isinstance(config.get(field), str) or not config[field]:
                raise ValueError(f"'{field}' must be a non-empty string")
        total, rollout = config.get("total_gpus"), config.get("rollout_gpus")
        if type(total) is not int or type(rollout) is not int or not 0 < rollout < total:
            raise ValueError(
                "'total_gpus' and 'rollout_gpus' must be integers, 0 < rollout < total"
            )
        if not isinstance(config.get("overrides") or {}, Mapping):
            raise ValueError("'overrides' must be a mapping")
        if int(config.get("dependent_jobs") or 0) < 0:
            raise ValueError("'dependent_jobs' must not be negative")

    @staticmethod
    def layout(config: Mapping[str, Any], gpus_per_node: int) -> tuple[int, int]:
        """(nodes of the job, nodes that serve rollouts)."""
        for name in ("total_gpus", "rollout_gpus"):
            if config[name] % gpus_per_node:
                raise ValueError(
                    f"'{name}' ({config[name]}) is not whole nodes of {gpus_per_node} GPUs"
                )
        return config["total_gpus"] // gpus_per_node, config["rollout_gpus"] // gpus_per_node

    @classmethod
    def command(cls, config: Mapping[str, Any], gpus_per_node: int) -> str:
        from nvflow.execution.runtime import CHECKPOINT_SAVE_BY_OVERRIDE

        nodes, rollout_nodes = cls.layout(config, gpus_per_node)
        resources = {"num_nodes": rollout_nodes, "gpus_per_node": gpus_per_node}
        placed = {
            "cluster": {"num_nodes": nodes, "gpus_per_node": gpus_per_node},
            "policy": {"generation": {"colocated": {"resources": resources}}},
        }
        source = str(config.get("source_dir") or "/opt/nemo-rl")
        words = [
            str(config.get("python") or "/opt/nemo_rl_venv/bin/python"),
            str(config.get("entrypoint") or ENTRYPOINT),
            "--config",
            str(config["config"]),
            *override_words(config.get("overrides") or {}),
            *override_words(placed),
        ]
        lines = ["set -euo pipefail"]
        if setup := str(config.get("setup") or "").strip():
            lines.append(setup)
        lines += [
            f"cd {shlex.quote(source)}",
            f"export PYTHONPATH={shlex.quote(source)}${{PYTHONPATH:+:$PYTHONPATH}}",
            f"{shlex.join(words)} {CHECKPOINT_SAVE_BY_OVERRIDE}",
        ]
        return "\n".join(lines)

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import (
            ArtifactDeclaration,
            CommandPlan,
            DependencyPlan,
            ResourceRequest,
            StagePlan,
            TaskPlan,
        )

        config = dict(context.config)
        self.validate_config(config)
        local = str(context.launcher_config.get("config") or "")
        if context.project_context is not None and not Path(local).is_file():
            raise ValueError(f"The NeMo-RL config does not exist: {local}")
        image = str(config.get("container") or "nemo-rl")
        gpus_per_node = context.target_gpus_per_node(image) or 8
        nodes, _ = self.layout(config, gpus_per_node)
        command = self.command(config, gpus_per_node)
        output_dir = str(config["output_dir"]).rstrip("/")
        tasks = []
        previous: str | None = None
        for job in range(int(config.get("dependent_jobs") or 0) + 1):
            task_id = f"{context.stage}.{context.expname}.{job}"
            tasks.append(
                TaskPlan(
                    task_id=task_id,
                    stage=context.stage,
                    name=f"{context.expname}-{job}",
                    # NVFlow's Slurm engine starts a Ray cluster for this operation and exports the save
                    # deadline of the partition.
                    operation="nemo_rl.grpo",
                    commands=(CommandPlan(command=command, container=image, runtime_role=image),),
                    resources=(
                        ResourceRequest(
                            role="policy",
                            nodes=nodes,
                            gpus_per_node=gpus_per_node,
                            partition=config.get("partition"),
                        ),
                    ),
                    dependencies=(
                        (DependencyPlan(previous, condition="after_any"),)
                        if previous
                        else tuple(
                            DependencyPlan(name, external=True) for name in context.run_after
                        )
                    ),
                    outputs=(
                        ArtifactDeclaration(
                            name="checkpoint", path=f"{output_dir}/checkpoints", kind="checkpoint"
                        ),
                    ),
                    parameters={
                        "experiment_name": context.expname,
                        "ray_application": True,
                        "slurm": {"sbatch_kwargs": "", "log_dir": f"{output_dir}/logs"},
                    },
                )
            )
            previous = task_id
        return StagePlan(stage=context.stage, tasks=tuple(tasks))
