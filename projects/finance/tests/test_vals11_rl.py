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

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from nvflow.core.workflow_definition import WorkflowDefinition, load_workflow
from nvflow.execution import TargetBinding, WorkflowPlanner
from nvflow.execution.target import resolve_target

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"


def _workflow(name: str) -> WorkflowDefinition:
    return load_workflow(WORKFLOWS / name)


def _environment(stage: dict[str, Any]) -> dict[str, Any]:
    return dict(stage["environments"]["finance_sec_search"])


def _server(environment: dict[str, Any]) -> dict[str, Any]:
    return dict(
        environment["gym"]["finance_sec_search_resources_server"]["resources_servers"][
            "finance_sec_search"
        ]
    )


def _beside_server(environment: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in environment["gym"].items()
        if key != "finance_sec_search_resources_server"
    }


def _differences(changed: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    return {
        key: changed.get(key)
        for key in changed.keys() | base.keys()
        if changed.get(key) != base.get(key)
    }


def test_the_profile_grades_with_the_rubric_reward_and_rejudge_with_the_binary_one() -> None:
    workflow = _workflow("grpo/vals11-rl.yaml")
    workflow.validate()
    rl_data = workflow.stage_runtime_config("rl_data")
    profile = workflow.stage_runtime_config("collect_rollouts")
    rejudge = workflow.stage_runtime_config("rejudge")
    profiled, regraded = _environment(profile), _environment(rejudge)
    teacher_workflow = _workflow("sdg/vals11-teacher-rl-web-on.yaml")
    teacher = _environment(teacher_workflow.stage_runtime_config("teacher"))
    check = teacher_workflow.stage_runtime_config("rubric_check")["substages"]

    assert workflow.config["pipeline_stages"] == ["rl_data", "collect_rollouts", "rejudge"]
    assert profiled["input_data"] == f"{rl_data['output_dir']}/finance_sec_search/train.jsonl"
    assert _differences(_server(profiled), _server(teacher)) == {
        "reward_mode": "rubric",
        "rubric_judge_prompt_template_fpath": check["requests"]["rubric_judge_prompt"],
        "cap_tool_dates_at_as_of_date": True,
    }
    assert _beside_server(profiled) == _beside_server(teacher)
    assert _differences(_server(regraded), _server(profiled)) == {"reward_mode": "binary"}
    assert _beside_server(regraded) == _beside_server(profiled)
    assert {key: value for key, value in regraded.items() if key != "gym"} == {
        key: value for key, value in profiled.items() if key != "gym"
    }
    assert profiled["models"]["judge"] == check["judge"]["rollout"]["models"]["policy"]
    assert profiled["models"]["judge"]["gym_model"]["return_token_id_information"] is False
    assert rejudge["rollouts_dir"] == profile["output_dir"]
    assert (profile["dependencies"], rejudge["dependencies"]) == (
        ["rl_data"],
        ["collect_rollouts"],
    )
    run = "/workflow-4-rl/nemotron-3.5-super-vl"
    assert profile["output_dir"].endswith(f"{run}/step-5-collect-rollouts")
    assert rejudge["output_dir"].endswith(f"{run}/step-6-rejudge")


def test_the_profile_answers_every_training_question_five_times_in_15_chunks() -> None:
    workflow = _workflow("grpo/vals11-rl.yaml")
    profile = workflow.stage_runtime_config("collect_rollouts")
    rejudge = workflow.stage_runtime_config("rejudge")
    rollout = profile["rollout"]
    policy = rollout["models"]["policy"]
    serve = policy["gym_model"]["vllm_serve_kwargs"]
    verification = rejudge["verification"]

    assert (
        rollout["max_num_samples"],
        rollout["num_repeats"],
        rollout["num_chunks"],
        rollout["dependent_jobs"],
        rollout["judge_servers"],
    ) == (None, 5, 15, 3, 2)
    assert _environment(profile)["responses_create_params"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "max_output_tokens": 65536,
    }
    assert policy["model"] == "/hf_models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
    assert (policy["container"], policy["num_gpus"], policy["server_nodes"]) == ("vllm", 4, 1)
    assert (serve["tool_call_parser"], serve["reasoning_parser"]) == ("qwen3_coder", "nemotron_v3")
    assert policy["gym_model"]["chat_template_kwargs"] == {"enable_thinking": True}
    for stage in (profile, rejudge):
        selection = stage["dataset_selection"]
        assert (selection["mode"], selection["min_std"]) == ("scalar_variance", 1e-6)
    assert profile["dataset_selection"]["scored_rollouts_metric"] == "rubric_weight_total"
    assert "scored_rollouts_metric" not in rejudge["dataset_selection"]
    assert (
        verification["mode"],
        verification["num_samples_in_parallel"],
        verification["dependent_jobs"],
    ) == ("fallback", 512, 3)


@pytest.mark.parametrize(("arm", "source"), [("rubric", "collect_rollouts"), ("binary", "rejudge")])
def test_each_arm_splits_the_questions_its_reward_selected_easiest_first(
    arm: str, source: str
) -> None:
    shared = _workflow("grpo/vals11-rl.yaml")
    workflow = _workflow(f"grpo/vals11-rl-{arm}.yaml")
    workflow.validate()
    split = workflow.stage_runtime_config("train_validation_split")

    assert workflow.config["pipeline_stages"] == ["train_validation_split", "training", "eval"]
    assert split["input_dir"] == shared.stage_runtime_config(source)["output_dir"]
    assert (split["input_contract"], split["dependencies"]) == ("dataset_selection", [])
    assert (split["val_ratio"], split["stratify_by"]) == (0.01, "question_type")
    assert (split["sort_by"], split["sort_order"]) == ("difficulty_profile.avg_reward", "desc")
    assert split["output_dir"].endswith(
        f"/workflow-4-rl/nemotron-3.5-super-vl/{arm}/step-7-train-validation-split"
    )
    for stage in ("collect_rollouts", "rejudge"):
        assert workflow.stage_runtime_config(stage) == shared.stage_runtime_config(stage)


@pytest.mark.parametrize(("arm", "step", "gpus"), [("rubric", 30, 96), ("binary", 50, 80)])
def test_each_arm_scores_a_kept_checkpoint_on_agentic_benchmarks_as_the_baselines_are(
    arm: str, step: int, gpus: int
) -> None:
    evaluation = _workflow(f"grpo/vals11-rl-{arm}.yaml").stage_runtime_config("eval")
    arm_dir = f"/workflow-4-rl/nemotron-3.5-super-vl/{arm}"

    assert evaluation["eval_steps"] == [step]
    assert (evaluation["campaign"], evaluation["preset"], evaluation["benchmarks"]) == (
        "base.yaml",
        "nemotron_3_5_super_vl",
        ["fabv11", "fabv21", "bfb", "frontier_finance"],
    )
    assert evaluation["eval_data_root"] == "/workspace/outputs/finance/baselines/step-1-eval-data"
    assert (evaluation["format"], evaluation["base_model"]) == (
        "megatron",
        "/hf_models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    )
    assert evaluation["checkpoint_path"].endswith(
        f"{arm_dir}/step-8-training/finance_sec_search/"
        f"grpo-nemotron-3.5-super-vl-120b-a12b-{gpus}g-tp2-cp16-seq256k"
    )
    assert evaluation["eval_output_dir"].endswith(f"{arm_dir}/step-9-eval")
    assert evaluation["conversion"] == {"strict": False}


def _agent(environment: dict[str, Any]) -> dict[str, Any]:
    return dict(environment["gym"]["finance_agent"]["responses_api_agents"]["finance_agent"])


@pytest.mark.parametrize(("arm", "reward"), [("rubric", {}), ("binary", {"reward_mode": "binary"})])
def test_each_arm_trains_in_the_profiles_environment_at_grpo_budgets(
    arm: str, reward: dict[str, str]
) -> None:
    workflow = _workflow(f"grpo/vals11-rl-{arm}.yaml")
    training = workflow.stage_runtime_config("training")
    split = workflow.stage_runtime_config("train_validation_split")
    trained = _environment(training)
    profiled = _environment(
        _workflow("grpo/vals11-rl.yaml").stage_runtime_config("collect_rollouts")
    )

    assert _differences(_server(trained), _server(profiled)) == {
        **reward,
        "max_rollout_time_seconds": 1800,
        "retrieval_responses_create_params": {
            "input": [],
            "temperature": 1.0,
            "top_p": 1.0,
            "max_output_tokens": 65536,
        },
    }
    assert _differences(_agent(trained), _agent(profiled)) == {"tool_call_timeout": 1800}
    assert {key: value for key, value in trained.items() if key != "gym"} == {
        key: value for key, value in profiled.items() if key != "gym"
    }
    assert training["data_source_dir"] == split["output_dir"]
    assert training["output_dir"].endswith(f"/nemotron-3.5-super-vl/{arm}/step-8-training")


def test_the_rubric_arm_trains_as_binary_does_with_two_judges_until_it_is_stopped() -> None:
    rubric_training, rubric = _nemo_rl_config(_workflow("grpo/vals11-rl-rubric.yaml"))
    binary_training, binary = _nemo_rl_config(_workflow("grpo/vals11-rl-binary.yaml"))
    rubric, binary = _without_generation_layout(rubric), _without_generation_layout(binary)

    assert (rubric_training["judge_servers"], binary_training.get("judge_servers", 1)) == (2, 1)
    assert (rubric["grpo"]["max_num_epochs"], binary["grpo"]["max_num_epochs"]) == (100, 1)
    assert {**rubric["grpo"], "max_num_epochs": 1} == binary["grpo"]
    for section in ("policy", "loss_fn", "checkpointing", "data"):
        assert rubric[section] == binary[section], section


def test_only_the_rubric_arm_generates_two_steps_ahead_on_16_nodes() -> None:
    layouts = {}
    for arm in ("rubric", "binary"):
        training, config = _nemo_rl_config(_workflow(f"grpo/vals11-rl-{arm}.yaml"))
        layouts[arm] = (
            training["total_gpus"],
            config["policy"]["generation"]["colocated"]["resources"]["num_nodes"],
            config["grpo"]["async_grpo"]["max_trajectory_age_steps"],
        )

    assert layouts == {"rubric": (96, 16, 2), "binary": (80, 12, 3)}


def _without_generation_layout(config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    del config["policy"]["generation"]["colocated"]["resources"]["num_nodes"]
    del config["grpo"]["async_grpo"]["max_trajectory_age_steps"]
    return config


def _nemo_rl_config(workflow: WorkflowDefinition) -> tuple[dict[str, Any], dict[str, Any]]:
    from nvflow.stages.nemo_rl.grpo import GRPOStage

    training = workflow.stage_runtime_config("training")
    training["presets_file"] = str(WORKFLOWS / "grpo/grpo_presets.yaml")
    stage = GRPOStage()
    ((_label, run, _expname),) = stage._resolve_run_configs(training, "training")
    return training, stage._resolve_nemo_rl_config(run, stage._load_presets(training))


def test_grpo_trains_super_at_the_sft_runs_length_and_layout_with_v1_async_generation() -> None:
    training, config = _nemo_rl_config(_workflow("grpo/vals11-rl-binary.yaml"))
    sft = _workflow("sft/vals11-sft.yaml").stage_runtime_config("training")["overrides"]["policy"]
    serve = _workflow("grpo/vals11-rl.yaml").config["policy_model"]["gym_model"][
        "vllm_serve_kwargs"
    ]
    policy, grpo = config["policy"], config["grpo"]
    generation, megatron = policy["generation"], policy["megatron_cfg"]
    chat = generation["vllm_cfg"]["http_server_serving_chat_kwargs"]
    retrieval = config["env"]["nemo_gym"]["finance_sec_search_resources_server"][
        "resources_servers"
    ]["finance_sec_search"]["retrieval_responses_create_params"]
    layout = (
        "tensor_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
    )

    def weight_update_env(env_vars: dict[str, str]) -> dict[str, str]:
        return {
            key: value for key, value in env_vars.items() if key.startswith(("NCCL_", "NRL_REFIT_"))
        }

    assert (training["backend"], training["total_gpus"]) == ("megatron", 80)
    assert {
        policy["max_total_sequence_length"],
        generation["vllm_cfg"]["max_model_len"],
        policy["sequence_packing"]["train_mb_tokens"],
        policy["sequence_packing"]["logprob_mb_tokens"],
    } == {sft["max_total_sequence_length"]}
    assert [megatron[key] for key in layout] == [sft["megatron_cfg"][key] for key in layout]
    assert generation["colocated"] == {
        "enabled": False,
        "resources": {"gpus_per_node": 4, "num_nodes": 12},
    }
    assert (grpo["async_grpo"]["enabled"], grpo["async_grpo"]["max_trajectory_age_steps"]) == (
        True,
        3,
    )
    assert (
        generation["vllm_cfg"]["enable_vllm_metrics_logger"],
        generation["vllm_cfg"]["vllm_metrics_logger_interval"],
    ) == (True, 0.5)
    assert config["env"]["should_log_nemo_gym_responses"] is True
    assert config["logger"]["wandb"]["log_nemo_gym_full_result_tables"] is True
    assert config["loss_fn"]["use_importance_sampling_correction"] is True
    assert config["loss_fn"]["force_on_policy_ratio"] is True
    assert policy["train_global_batch_size"] == (
        grpo["num_prompts_per_step"] * grpo["num_generations_per_prompt"]
    )
    vllm = generation["vllm_cfg"]
    assert vllm["expert_parallel_size"] % vllm["tensor_parallel_size"] == 0
    assert (retrieval["temperature"], retrieval["top_p"], retrieval["max_output_tokens"]) == (
        generation["temperature"],
        generation["top_p"],
        generation["max_new_tokens"],
    )
    assert generation["vllm_kwargs"]["compilation_config"]["backend"] == "eager"
    assert "NRL_REFIT_NUM_BUFFERS" in megatron["env_vars"]
    assert weight_update_env(generation["vllm_cfg"]["env_vars"]) == weight_update_env(
        megatron["env_vars"]
    )
    assert (config["data"]["shuffle"], grpo["masked_reward_policy"]) == (False, "exclude")
    assert (grpo["val_period"], grpo["val_at_start"], grpo["val_at_end"]) == (0, False, False)
    checkpointing = config["checkpointing"]
    assert checkpointing["metric_name"] is None
    assert (
        checkpointing["save_period"],
        checkpointing["keep_top_k"],
        checkpointing.get("ft_save_period"),
        checkpointing["ft_keep_latest_k"],
    ) == (10, None, None, 1)
    assert (chat["tool_parser"], chat["reasoning_parser"]) == (
        serve["tool_call_parser"],
        serve["reasoning_parser"],
    )
    assert chat["chat_template"] == policy["tokenizer"]["chat_template"]


def _planned_tasks(workflow: WorkflowDefinition, stages: list[str], tmp_path: Path) -> list[Any]:
    target = tmp_path / "site.yaml"
    target.write_text("executor: slurm\ngpus_per_node: 4\n")
    binding = TargetBinding.resolve(workflow.cluster, "site")
    graph = WorkflowPlanner(workflow, binding).execution_graph(
        resolve_target(binding, target), stages=stages, live=False
    )
    return [task for stage in graph.stages for task in stage.tasks]


@pytest.mark.requires_nemo
@pytest.mark.parametrize("arm", ["rubric", "binary"])
def test_each_arms_eval_converts_with_nemo_rls_converter_without_strict(
    arm: str, tmp_path: Path
) -> None:
    tasks = _planned_tasks(_workflow(f"grpo/vals11-rl-{arm}.yaml"), ["eval"], tmp_path)

    [convert] = [task for task in tasks if task.name.endswith("-convert")]
    assert "examples/converters/convert_megatron_to_hf.py" in convert.commands[0].command
    assert "--no-strict" in convert.commands[0].command


@pytest.mark.requires_nemo
def test_the_profiles_15_chunks_share_two_judges_on_68_gpus(tmp_path: Path) -> None:
    tasks = _planned_tasks(_workflow("grpo/vals11-rl.yaml"), ["collect_rollouts"], tmp_path)
    collects = [task for task in tasks if "collect-rollouts" in task.name]
    firsts = [task for task in collects if task.name.endswith("-attempt-0")]
    commands = "\n".join(command.command for task in collects for command in task.commands)

    assert (len(firsts), len(collects)) == (2, 8)
    assert [
        [
            "policy" if r.role.endswith("-policy") else r.role.rsplit("-", 2)[-2]
            for r in task.resources
        ]
        for task in firsts
    ] == [["policy"] * 8 + ["judge"], ["policy"] * 7 + ["judge"]]
    assert sum(r.nodes * (r.gpus_per_node or 0) for task in firsts for r in task.resources) == 68
    assert "+judge_model.responses_api_models.vllm_model.return_token_id_information=false" in (
        commands
    )
    assert {resource.nodes for task in collects for resource in task.resources} == {1}
    assert "--language-model-only --tool-call-parser qwen3_coder" in commands
    assert "--reasoning-parser nemotron_v3" in commands
    [selection] = [task for task in tasks if "build-training-dataset" in task.name]
    assert '"scored_rollouts_metric":"rubric_weight_total"' in selection.commands[0].command


@pytest.mark.requires_nemo
def test_the_rubric_arms_judges_start_on_slurm_nodes_only() -> None:
    from nvflow.execution import PlanningContext
    from nvflow.stages.nemo_rl.grpo import GRPOStage

    training = _workflow("grpo/vals11-rl-rubric.yaml").stage_runtime_config("training")
    training["presets_file"] = str(WORKFLOWS / "grpo/grpo_presets.yaml")
    context = PlanningContext(
        stage="training",
        config=training,
        launcher_config=training,
        target=TargetBinding.resolve("test"),
        expname="training",
        run_after=(),
        engine="ray",
        gpu_topology={"*": 4},
    )

    with pytest.raises(ValueError, match="the ray engine starts one"):
        GRPOStage().plan(context)


@pytest.mark.requires_nemo
@pytest.mark.parametrize(("arm", "nodes", "judges_per_job"), [("rubric", 24, 2), ("binary", 20, 1)])
def test_each_arms_grpo_trains_beside_its_judges_in_up_to_three_4_hour_jobs(
    arm: str, nodes: int, judges_per_job: int, tmp_path: Path
) -> None:
    workflow = _workflow(f"grpo/vals11-rl-{arm}.yaml")
    tasks = _planned_tasks(workflow, ["training"], tmp_path)
    trainings = [task for task in tasks if "-grpo-" in task.name]
    judges = [task for task in tasks if "-judge-" in task.name and "cleanup" not in task.name]
    command = "\n".join(command.command for command in trainings[0].commands)

    assert (len(trainings), len(judges)) == (3, 3)
    assert all(task.parameters["slurm"]["requeue"] is False for task in trainings + judges)
    assert {(r.nodes, r.gpus_per_node) for task in trainings for r in task.resources} == {
        (nodes, 4)
    }
    assert {(r.nodes, r.gpus_per_node) for task in judges for r in task.resources} == {
        (judges_per_job, 4)
    }
    assert {task.commands[0].readiness.count(",") + 1 for task in judges} == {judges_per_job}
    assert {r.partition for task in trainings + judges for r in task.resources} == {None}
    assert "examples/nemo_gym/run_grpo_nemo_gym.py" in command
    assert f"{arm}/step-8-training/finance_sec_search/" in command
    assert f"grpo-nemotron-3.5-super-vl-120b-a12b-{nodes * 4}g-tp2-cp16-seq256k" in command
    assert f"{workflow.stage_runtime_config('eval')['checkpoint_path']}/checkpoints" in command
    exemption = json.loads(trainings[0].parameters["slurm"]["sbatch_kwargs"]["comment"])
    assert set(exemption["OccupiedIdleGPUsJobReaper"]) == {
        "exemptIdleTimeMins",
        "reason",
        "description",
    }
