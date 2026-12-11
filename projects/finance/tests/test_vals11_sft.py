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

"""Tests for the VALS 1.1 SFT workflow and its smoke run."""

from __future__ import annotations

import base64
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from nvflow.core.workflow_definition import WorkflowDefinition, load_workflow
from nvflow.execution import TargetBinding, WorkflowPlanner
from nvflow.execution.target import resolve_target

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows/sft"
PASSTHROUGH_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
# 7,417 training records at a global batch of 32.
STEPS_PER_EPOCH = 231


def _workflow() -> WorkflowDefinition:
    return load_workflow(WORKFLOWS / "vals11-sft.yaml")


def _planned_tasks(
    workflow: WorkflowDefinition,
    stages: list[str],
    tmp_path: Path,
    site: str = "executor: slurm\n",
) -> list[Any]:
    target = tmp_path / "site.yaml"
    target.write_text(site)
    binding = TargetBinding.resolve(workflow.cluster, "site")
    graph = WorkflowPlanner(workflow, binding).execution_graph(
        resolve_target(binding, target), stages=stages, live=False
    )
    return [task for stage in graph.stages for task in stage.tasks]


def _nemo_rl_config(command: str) -> dict[str, Any]:
    """The NeMo-RL config the training command writes before it starts."""
    [payload] = re.findall(r"echo (\S+) \| base64 -d", command)
    return yaml.safe_load(base64.b64decode(payload))


def test_eval_scores_each_epochs_checkpoint_on_agentic_benchmarks_as_the_baselines_are() -> None:
    workflow = _workflow()
    training = workflow.stage_runtime_config("training")
    evaluation = workflow.stage_runtime_config("eval")

    assert workflow.config["pipeline_stages"][-1] == "eval"
    assert evaluation["dependencies"] == ["training"]
    overrides = training["overrides"]
    epochs = overrides["sft"]["max_num_epochs"]
    assert evaluation["eval_steps"] == [STEPS_PER_EPOCH * epoch for epoch in range(1, epochs + 1)]
    # NeMo-RL saves only every save_period or ft_save_period steps and at the last one.
    checkpointing = overrides["checkpointing"]
    assert all(
        step % checkpointing["save_period"] == 0
        or step % checkpointing["ft_save_period"] == 0
        or step == epochs * STEPS_PER_EPOCH
        for step in evaluation["eval_steps"]
    )
    assert (evaluation["campaign"], evaluation["preset"], evaluation["benchmarks"]) == (
        "base.yaml",
        "nemotron_3_5_super_vl",
        ["fabv11", "fabv21", "bfb", "frontier_finance"],
    )
    assert evaluation["eval_data_root"] == "/workspace/outputs/finance/baselines/step-1-eval-data"
    assert evaluation["checkpoint_path"] == (
        f"{training['output_dir']}/model-nemotron-3.5-super-vl-120b-a12b-32g-tp2-pp1-cp16-seq256k"
    )
    assert (evaluation["format"], evaluation["base_model"]) == (
        "megatron",
        training["hf_checkpoint_path"],
    )
    assert evaluation["eval_output_dir"].endswith("/workflow-3-sft/step-3-eval")


@pytest.mark.requires_nemo
def test_eval_converts_the_checkpoint_on_one_node_of_the_target(tmp_path: Path) -> None:
    tasks = _planned_tasks(
        _workflow(), ["eval"], tmp_path, site="executor: slurm\ngpus_per_node: 4\n"
    )

    [convert] = [task for task in tasks if task.name.endswith("-step462-convert")]
    assert [(r.nodes, r.gpus_per_node) for r in convert.resources] == [(1, 4)]
    assert "examples/converters/convert_megatron_to_hf.py" in convert.commands[0].command
    assert "--no-strict" not in convert.commands[0].command


@pytest.mark.requires_nemo
def test_eval_gives_frontier_finance_three_follow_up_jobs(tmp_path: Path) -> None:
    tasks = _planned_tasks(_workflow(), ["eval"], tmp_path)

    attempt = re.compile(r"-step462-(\w+)-job-0-collect-rollouts-chunk-0-attempt-")
    attempts = Counter(match.group(1) for task in tasks if (match := attempt.search(task.name)))
    assert attempts == {"fabv11": 1, "fabv21": 1, "bfb": 1, "frontier_finance": 4}


def test_training_reads_the_rendered_turns_at_their_length() -> None:
    workflow = _workflow()
    data = workflow.stage_runtime_config("rendered_sft_data")
    training = workflow.stage_runtime_config("training")
    overrides = training["overrides"]

    assert training["training_data"] == f"{data['output_dir']}/train.jsonl"
    assert training["validation_data"] == f"{data['output_dir']}/validation.jsonl"
    assert data["tokenizer"] == training["hf_checkpoint_path"]
    assert data["chat_template"] == f"{training['hf_checkpoint_path']}/chat_template.jinja"
    assert data["max_tokens"] == overrides["policy"]["max_total_sequence_length"]
    assert overrides["checkpointing"]["save_period"] % overrides["sft"]["val_period"] == 0


@pytest.mark.requires_nemo
def test_training_plans_32_gpu_jobs_that_train_every_epoch(tmp_path: Path) -> None:
    workflow = _workflow()
    tasks = _planned_tasks(workflow, ["training"], tmp_path)

    assert {
        resource.nodes * resource.gpus_per_node for task in tasks for resource in task.resources
    } == {32}
    assert f"{workflow.stage_runtime_config('eval')['checkpoint_path']}/checkpoints" in (
        tasks[0].commands[0].command
    )
    config = _nemo_rl_config(tasks[0].commands[0].command)
    policy, megatron = config["policy"], config["policy"]["megatron_cfg"]
    assert "defaults" not in config
    assert config["sft"]["max_num_steps"] > config["sft"]["max_num_epochs"] * STEPS_PER_EPOCH
    assert config["checkpointing"]["ft_save_period"] == STEPS_PER_EPOCH
    assert megatron["scheduler"]["lr_decay_style"] == "constant"
    assert megatron["scheduler"]["override_opt_param_scheduler"] is True
    data = config["data"]
    assert (data["add_bos"], data["add_eos"]) == (False, False)
    assert data["default"]["dataset_name"] == "openai_format"
    assert data["default"]["use_preserving_dataset"] is True
    assert (data["default"]["input_key"], data["default"]["output_key"]) == (None, None)
    assert policy["tokenizer"]["chat_template"] == PASSTHROUGH_TEMPLATE
    assert policy["tokenizer"]["chat_template_kwargs"] is None
    assert (policy["offload_policy_before_refit"], policy["offload_optimizer_for_refit"]) == (
        False,
        True,
    )
    assert policy["sequence_packing"]["enabled"] is True
    assert (megatron["mtp_num_layers"], megatron["mtp_loss_scaling_factor"]) == (5, 0.3)
    assert megatron["mtp_use_repeated_layer"] is True
    assert megatron["freeze_vision_model"] is True


def test_the_full_run_renders_every_record() -> None:
    assert _workflow().stage_runtime_config("rendered_sft_data")["max_records"] is None
