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
"""The RL training stage: the jobs and the trainer command it plans, without a cluster."""

import pytest
from nvgdp_pdf.stages import RLTrainingStage, override_words

from nvflow.execution import PlanningContext, TargetBinding

TRAIN = {
    "config": "/code/projects/gdp-pdf/configs/rl/grpo.yaml",
    "output_dir": "/run/training",
    "total_gpus": 40,
    "rollout_gpus": 8,
    "overrides": {
        "policy": {"model_name": "/models/start", "megatron_cfg": {"train_iters": 2}},
        "data": {"validation": None},
        "grpo": {"overlong_filtering": True},
    },
}


def context(config, run_after=()):
    return PlanningContext(
        stage="train",
        config=config,
        launcher_config=config,
        target=TargetBinding(cluster="my_cluster", source="override"),
        expname="rl-train",
        run_after=run_after,
    )


def test_overrides_set_dotted_keys_in_the_order_given():
    assert list(override_words(TRAIN["overrides"])) == [
        "++policy.model_name=/models/start",
        "++policy.megatron_cfg.train_iters=2",
        "++data.validation=null",
        "++grpo.overlong_filtering=true",
    ]


def test_one_job_runs_the_trainer_in_the_images_checkout_and_names_the_rollout_nodes():
    [task] = RLTrainingStage().plan(context(TRAIN, run_after=("rl-tasks",))).tasks
    [command] = task.commands
    assert command.command.splitlines() == [
        "set -euo pipefail",
        "cd /opt/nemo-rl",
        "export PYTHONPATH=/opt/nemo-rl${PYTHONPATH:+:$PYTHONPATH}",
        "/opt/nemo_rl_venv/bin/python examples/run_grpo_single_controller.py "
        "--config /code/projects/gdp-pdf/configs/rl/grpo.yaml "
        "++policy.model_name=/models/start ++policy.megatron_cfg.train_iters=2 "
        "++data.validation=null ++grpo.overlong_filtering=true "
        "++cluster.num_nodes=5 ++cluster.gpus_per_node=8 "
        "++policy.generation.colocated.resources.num_nodes=1 "
        "++policy.generation.colocated.resources.gpus_per_node=8 "
        "${NVFLOW_CHECKPOINT_SAVE_BY:+++checkpointing.checkpoint_must_save_by="
        "$NVFLOW_CHECKPOINT_SAVE_BY}",
    ]
    assert (command.container, command.runtime_role) == ("nemo-rl", "nemo-rl")
    [resources] = task.resources
    assert (resources.nodes, resources.gpus_per_node, resources.partition) == (5, 8, None)
    assert task.operation == "nemo_rl.grpo" and task.parameters["ray_application"] is True
    assert task.parameters["slurm"]["log_dir"] == "/run/training/logs"
    assert task.parameters["slurm"]["sbatch_kwargs"] == ""
    assert [(d.upstream, d.external) for d in task.dependencies] == [("rl-tasks", True)]
    assert [output.path for output in task.outputs] == ["/run/training/checkpoints"]


def test_your_image_checkout_entry_point_and_setup_are_used_as_given():
    config = {
        **TRAIN,
        "overrides": {},
        "container": "my-trainer",
        "source_dir": "/src/trainer",
        "python": "/venv/bin/python",
        "entrypoint": "examples/nemo_gym/run_grpo_nemo_gym.py",
        "setup": "source /src/activate.sh",
        "partition": "gpu",
    }
    [task] = RLTrainingStage().plan(context(config)).tasks
    lines = task.commands[0].command.splitlines()
    assert lines[1:4] == [
        "source /src/activate.sh",
        "cd /src/trainer",
        "export PYTHONPATH=/src/trainer${PYTHONPATH:+:$PYTHONPATH}",
    ]
    assert lines[4].startswith("/venv/bin/python examples/nemo_gym/run_grpo_nemo_gym.py --config ")
    assert task.commands[0].container == "my-trainer"
    assert task.resources[0].partition == "gpu"


def test_dependent_jobs_wait_for_the_job_before_them_however_it_ended():
    tasks = RLTrainingStage().plan(context({**TRAIN, "dependent_jobs": 2})).tasks
    assert [task.name for task in tasks] == ["rl-train-0", "rl-train-1", "rl-train-2"]
    assert len({task.commands[0].command for task in tasks}) == 1
    assert [[(d.upstream, d.condition) for d in task.dependencies] for task in tasks] == [
        [],
        [("train.rl-train.0", "after_any")],
        [("train.rl-train.1", "after_any")],
    ]


def test_sbatch_options_reach_every_training_job():
    options = {"mem": "900G", "cpus_per_task": 16}
    config = {**TRAIN, "dependent_jobs": 2, "stage_kwargs": {"sbatch_kwargs": options}}
    tasks = RLTrainingStage().plan(context(config)).tasks
    assert [task.parameters["slurm"]["sbatch_kwargs"] for task in tasks] == [options] * 3
    assert all("900G" not in task.commands[0].command for task in tasks)
    with pytest.raises(ValueError, match="sbatch_kwargs"):
        RLTrainingStage().plan(context({**TRAIN, "stage_kwargs": {"sbatch_kwargs": "900G"}}))


def test_the_stage_refuses_a_layout_it_cannot_place():
    stage = RLTrainingStage()
    for missing in ("config", "output_dir"):
        with pytest.raises(ValueError, match=missing):
            stage.validate_config({k: v for k, v in TRAIN.items() if k != missing})
    for total, rollout in ((40, 0), (40, 40), (40, "8")):
        with pytest.raises(ValueError, match="0 < rollout < total"):
            stage.validate_config({**TRAIN, "total_gpus": total, "rollout_gpus": rollout})
    with pytest.raises(ValueError, match="'overrides' must be a mapping"):
        stage.validate_config({**TRAIN, "overrides": ["grpo.max_num_steps=2"]})
    with pytest.raises(ValueError, match="not whole nodes of 8 GPUs"):
        stage.plan(context({**TRAIN, "rollout_gpus": 4}))
