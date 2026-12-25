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
"""The two worker stages: the jobs each one plans, without a cluster."""

import json
import shlex

import pytest
from nvgdp_pdf.stages import ServedWorkerStage, WorkerStage
from omegaconf import OmegaConf

from nvflow.execution import PlanningContext, TargetBinding

RUN = {
    "conditioning": {"skills": True, "failures": False},
    "run_dir": "/r/run",
    "documents": "/r/documents.jsonl",
    "settings": {"assign": {"tasks_per_document": 2}, "criteria": {"enabled": ["verified"]}},
}
WORKER = {
    "worker": "nvgdp_pdf.sdg.worker",
    "arguments": {"operation": "verify", "run": RUN},
    "output_dir": "/r/run/verify/",
    "cpus_per_task": 8,
    "memory": "32G",
    "time": "08:00:00",
}
SERVER = {
    "model": "/hf_models/author",
    "gpus": 8,
    "nodes": 2,
    "args": "--served-model-name author --tensor-parallel-size 8",
}


def context(config):
    return PlanningContext(
        stage="work",
        config=config,
        launcher_config=config,
        target=TargetBinding(cluster="my_cluster", source="override"),
        expname="sdg-full-verify",
        run_after=(),
    )


def test_worker_stage_plans_one_cpu_job_that_ends_with_its_completion_file():
    [task] = WorkerStage().plan(context(WORKER)).tasks
    [command] = task.commands
    # A mapping-valued argument reaches the worker as one JSON word, whatever it holds.
    words = shlex.split(command.command.rsplit(" && ", 1)[-1])
    assert words[:6] == ["python3", "-m", "nvgdp_pdf.sdg.worker", "--operation", "verify", "--run"]
    assert words[6] == json.dumps(RUN, sort_keys=True) and len(words) == 7
    assert json.loads(words[6]) == RUN
    assert command.container == "nemo-gym" and task.name == "sdg-full-verify"
    assert "export PATH=/opt/nemo_gym_venv/bin:" in command.command
    assert task.task_id == "work.0"
    assert [(output.name, output.path) for output in task.outputs] == [
        ("completion", "/r/run/verify/completion.json")
    ]
    assert task.parameters["log_dir"] == "/r/run/verify/logs"
    assert task.parameters["sbatch_kwargs"] == {
        "cpus_per_task": 8,
        "mem": "32G",
        "time": "08:00:00",
    }
    assert task.resources[0].gpus_per_node == 0 and "model" not in task.parameters
    # Another image is an option of the stage.
    [task] = WorkerStage().plan(context({**WORKER, "container": "custom"})).tasks
    assert task.commands[0].container == "custom"
    assert "nemo_gym_venv" not in task.commands[0].command
    for missing in ("worker", "output_dir"):
        with pytest.raises(ValueError, match=missing):
            WorkerStage().validate_config({k: v for k, v in WORKER.items() if k != missing})


def test_worker_stage_needs_the_worker_s_arguments_as_a_mapping():
    without = {k: v for k, v in WORKER.items() if k != "arguments"}
    for arguments in ({}, None, "--operation verify", ["operation", "verify"]):
        with pytest.raises(ValueError, match="'arguments' must be a mapping"):
            WorkerStage().validate_config({**without, "arguments": arguments})
    with pytest.raises(ValueError, match="'arguments' must be a mapping"):
        WorkerStage().validate_config(without)
    # The stage is refused before it is planned.
    with pytest.raises(ValueError, match="'arguments' must be a mapping"):
        WorkerStage().plan(context(without))
    for shards in (0, -1, "2", 1.5):
        with pytest.raises(ValueError, match="'shards' must be a positive integer"):
            WorkerStage().validate_config({**WORKER, "shards": shards})


def test_served_worker_stage_starts_a_model_server_on_the_jobs_own_gpus():
    [task] = ServedWorkerStage().plan(context({**WORKER, "server": SERVER})).tasks
    assert task.operation == "command_groups"
    service, worker = task.commands
    [resource] = task.resources
    assert service.kind == "service" and service.container == "vllm"
    assert worker.kind == "command" and worker.container == "nemo-gym"
    assert service.group == worker.group == resource.role == task.name
    assert (resource.gpus_per_node, resource.nodes) == (8, 2)
    assert resource.exclusive and resource.partition is None
    assert "--model /hf_models/author" in service.command
    assert SERVER["args"] in service.command and "ray start" in service.command
    assert "--port 5000" in service.command
    assert service.readiness.endswith(":5000/health")
    assert worker.command.index(service.readiness) < worker.command.index("nvgdp_pdf.sdg.worker")
    assert task.parameters["sbatch_kwargs"]["time"] == WORKER["time"]
    placed = {**SERVER, "container": "/images/vllm.sqsh", "partition": "gpu"}
    [task] = ServedWorkerStage().plan(context({**WORKER, "server": placed})).tasks
    assert task.commands[0].container == "/images/vllm.sqsh"
    assert task.resources[0].partition == "gpu"
    with pytest.raises(ValueError, match="'model' and 'gpus'"):
        ServedWorkerStage().validate_config({**WORKER, "server": {"model": "/m"}})
    with pytest.raises(ValueError, match="Unknown 'server' options: port"):
        ServedWorkerStage().validate_config({**WORKER, "server": {**SERVER, "port": 8000}})
    with pytest.raises(ValueError, match="'arguments' must be a mapping"):
        ServedWorkerStage().validate_config(
            {k: v for k, v in {**WORKER, "server": SERVER}.items() if k != "arguments"}
        )


@pytest.mark.parametrize("nodes", [1, 2])
def test_mp_uses_the_native_launcher_without_ray(nodes):
    server = {**SERVER, "nodes": nodes, "args": "--distributed-executor-backend mp"}
    [task] = ServedWorkerStage().plan(context({**WORKER, "server": server})).tasks
    service, _ = task.commands
    assert "nvflow.integrations.model_servers.serve" in service.command
    assert "ray start" not in service.command
    assert ("--node_rank ${SLURM_PROCID:-0}" in service.command) == (nodes > 1)
    assert ("--dist_init_addr ${SLURM_MASTER_NODE:-localhost}" in service.command) == (nodes > 1)


def test_worker_stage_can_pass_named_arguments_after_a_setup_command():
    config = {
        **WORKER,
        "worker": "nvgdp_pdf.documents",
        "arguments": {"input": "/data/pdfs.jsonl", "output_dir": "/r/documents", "workers": 8},
        "setup": "export PYTHONPATH=/opt/nemo-gym:$PYTHONPATH",
    }
    [task] = WorkerStage().plan(context(config)).tasks
    assert task.commands[0].command == (
        "export PATH=/opt/nemo_gym_venv/bin:$PATH && "
        "export PYTHONPATH=/opt/nemo-gym:$PYTHONPATH && "
        "python3 -m nvgdp_pdf.documents --input /data/pdfs.jsonl --output_dir /r/documents --workers 8"
    )
    # A list is passed as JSON too, and a value with quotes or spaces stays one word.
    config["arguments"] = {"pages": [1, 2], "note": "the user's own words"}
    [task] = WorkerStage().plan(context(config)).tasks
    assert shlex.split(task.commands[0].command.rsplit(" && ", 1)[-1])[3:] == [
        "--pages",
        "[1, 2]",
        "--note",
        "the user's own words",
    ]


def test_shards_plan_one_job_each_with_its_own_folder_and_shard_arguments():
    author = {
        **WORKER,
        "arguments": {"operation": "author", "run": RUN},
        "output_dir": "/r/run/author",
    }
    # A workflow writes `run: ${run}` once per stage; the worker gets the mapping itself, as JSON.
    workflow = OmegaConf.create(
        {
            "run_dir": "/r/run",
            "shards": 3,
            "run": {**RUN, "run_dir": "${run_dir}"},
            "author": {
                **author,
                "arguments": {"operation": "author", "run": "${run}"},
                "output_dir": "${run_dir}/author",
                "shards": "${shards}",
            },
        }
    )
    tasks = WorkerStage().plan(context(workflow.author)).tasks
    assert [task.task_id for task in tasks] == ["work.0", "work.1", "work.2"]
    assert [task.name for task in tasks] == [f"sdg-full-verify-shard-{n}" for n in range(3)]
    for index, task in enumerate(tasks):
        [command] = task.commands
        assert shlex.split(command.command.rsplit(" && ", 1)[-1])[3:] == [
            "--operation",
            "author",
            "--run",
            json.dumps(RUN, sort_keys=True),
            "--shard",
            str(index),
            "--shards",
            "3",
        ]
        # Each job is finished by the completion file in its own folder, and logs there.
        assert [(output.name, output.path) for output in task.outputs] == [
            ("completion", f"/r/run/author/shard-{index}/completion.json")
        ]
        assert task.parameters["log_dir"] == f"/r/run/author/shard-{index}/logs"
        assert task.parameters["sbatch_kwargs"]["cpus_per_task"] == 8
        assert not task.dependencies  # the shards run side by side
    # One shard is still a shard: the stages after it read `shard-*`.
    [only] = WorkerStage().plan(context({**author, "shards": 1})).tasks
    assert only.outputs[0].path == "/r/run/author/shard-0/completion.json"
    assert shlex.split(only.commands[0].command)[-4:] == ["--shard", "0", "--shards", "1"]
    assert only.task_id == "work.0" and only.name == "sdg-full-verify-shard-0"
    # Without `shards` the worker gets neither argument and writes to the stage's folder.
    [whole] = WorkerStage().plan(context(author)).tasks
    assert "--shard" not in whole.commands[0].command
    assert whole.outputs[0].path == "/r/run/author/completion.json"
    # A served stage starts one server per shard.
    served = {**author, "shards": 2, "server": SERVER}
    tasks = ServedWorkerStage().plan(context(served)).tasks
    assert all("--model /hf_models/author" in task.commands[0].command for task in tasks)
    assert [task.resources[0].gpus_per_node for task in tasks] == [8, 8]
    assert [task.outputs[0].path for task in tasks] == [
        "/r/run/author/shard-0/completion.json",
        "/r/run/author/shard-1/completion.json",
    ]
