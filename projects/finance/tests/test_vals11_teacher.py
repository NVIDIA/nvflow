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

from pathlib import Path
from typing import Any

import pytest
import yaml
from omegaconf import OmegaConf

from nvflow.core.workflow_definition import (
    WorkflowDefinition,
    load_config_with_inheritance,
    load_workflow,
)
from nvflow.execution import TargetBinding, WorkflowPlanner
from nvflow.execution.engines.slurm import _job_groups
from nvflow.execution.target import resolve_target

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows/sdg"
DATASETS = [
    (question_set, dataset) for question_set in ("sft", "rl") for dataset in ("web_off", "web_on")
] + [("sft", "held_out_web_off"), ("sft", "held_out_web_on")]


def _workflow(question_set: str, dataset: str) -> WorkflowDefinition:
    name = dataset.replace("_", "-")
    return load_workflow(WORKFLOWS / f"vals11-teacher-{question_set}-{name}.yaml")


def _workflow_file(path: str) -> dict[str, Any]:
    """Another workflow's file as written, without its base or interpolations."""
    return yaml.safe_load((WORKFLOWS / path).read_text())


def _teacher_environment(workflow: WorkflowDefinition) -> dict[str, Any]:
    [environment] = workflow.stage_runtime_config("teacher")["environments"].values()
    return dict(environment)


def _environment(question_set: str, dataset: str) -> dict[str, Any]:
    return _teacher_environment(_workflow(question_set, dataset))


@pytest.mark.parametrize(("question_set", "dataset"), DATASETS)
def test_each_run_answers_one_workflow_1_dataset(question_set: str, dataset: str) -> None:
    workflow = _workflow(question_set, dataset)
    environment = _teacher_environment(workflow)
    server = environment["gym"]["finance_sec_search_resources_server"]["resources_servers"][
        "finance_sec_search"
    ]

    assert environment["input_data"].endswith(
        f"/workflow-1-prepare/{question_set}/step-2-build-pools/1-render/{dataset}.jsonl"
    )
    assert server["tavily_api_key"] == "${oc.env:TAVILY_API_KEY}"
    assert server["edgar_search_mode"] == "local"
    assert server["local_edgar_index_path"].endswith("/step-1-index/sp500_sec_fts.sqlite")
    assert server["reward_mode"] == "binary"


def test_every_dataset_runs_the_same_environment() -> None:
    environments = [_environment(question_set, dataset) for question_set, dataset in DATASETS]
    for environment in environments:
        del environment["input_data"]

    assert all(environment == environments[0] for environment in environments)


@pytest.mark.parametrize(
    ("question_set", "dataset", "chunks"),
    [
        ("sft", "web_off", 4),
        ("sft", "web_on", 4),
        ("sft", "held_out_web_off", 1),
        ("sft", "held_out_web_on", 1),
        ("rl", "web_off", 20),
        ("rl", "web_on", 13),
    ],
)
def test_each_dataset_runs_in_its_chunks(question_set: str, dataset: str, chunks: int) -> None:
    rollout = _workflow(question_set, dataset).stage_runtime_config("teacher")["rollout"]

    assert rollout["num_chunks"] == chunks


@pytest.mark.parametrize("dataset", ["web_off", "web_on", "held_out_web_off", "held_out_web_on"])
def test_sft_runs_only_collect_traces(dataset: str) -> None:
    assert _workflow("sft", dataset).config["pipeline_stages"] == ["teacher", "select_traces"]


def test_rl_web_off_builds_rubrics_from_its_traces() -> None:
    workflow = _workflow("rl", "web_off")
    workflow.validate()
    teacher = workflow.stage_runtime_config("teacher")

    assert workflow.config["pipeline_stages"] == [
        "teacher",
        "select_traces",
        "rubrics",
        "rubric_check",
    ]
    assert teacher["dependencies"] == []
    assert teacher["rollout"]["dependent_jobs"] == 0
    steps = _rubric_steps(workflow)
    assert steps["inputs"]["max_records"] is None
    assert steps["inputs"]["output_dir"].endswith(
        "/web_off/kimi-k3.1-pro/step-2-rubric-inputs/trace"
    )
    assert (
        steps["build"]["rollout"]["num_chunks"],
        steps["heldout_negative"]["rollout"]["num_chunks"],
        steps["judge"]["rollout"]["num_chunks"],
    ) == (6, 6, 16)


@pytest.mark.parametrize("dataset", ["web_off", "web_on"])
def test_only_a_run_on_every_trace_writes_the_full_runs_folders(dataset: str) -> None:
    workflow = _workflow("rl", dataset)
    inputs = _rubric_steps(workflow)["inputs"]
    full_run_folder = f"/step-2-rubric-inputs/{workflow.config['rubric_context']}"

    assert (inputs["max_records"] is None) == inputs["output_dir"].endswith(full_run_folder)


def test_rl_web_off_chains_no_spare_attempts_rl_web_on_one_and_the_sft_runs_two() -> None:
    attempts = {
        (question_set, dataset): _workflow(question_set, dataset).stage_runtime_config("teacher")[
            "rollout"
        ]["dependent_jobs"]
        for question_set, dataset in DATASETS
    }

    assert attempts == {
        key: {("rl", "web_off"): 0, ("rl", "web_on"): 1}.get(key, 2) for key in attempts
    }


def _rubric_steps(workflow: WorkflowDefinition) -> dict[str, dict[str, Any]]:
    return {
        **workflow.stage_runtime_config("rubrics")["substages"],
        **workflow.stage_runtime_config("rubric_check")["substages"],
    }


def test_rl_web_on_builds_rubrics_from_its_traces() -> None:
    workflow = _workflow("rl", "web_on")
    workflow.validate()
    rubrics = workflow.stage_runtime_config("rubrics")
    check = workflow.stage_runtime_config("rubric_check")

    assert workflow.config["pipeline_stages"] == [
        "teacher",
        "select_traces",
        "rubrics",
        "rubric_check",
    ]
    assert (rubrics["dependencies"], check["dependencies"]) == (["select_traces"], ["rubrics"])
    assert rubrics["container"] == check["container"] == "nemo-gym"
    assert list(rubrics["substages"]) == ["inputs", "build", "heldout_negative"]
    assert list(check["substages"]) == ["requests", "judge", "decide", "grpo_data"]


def test_each_rubric_step_reads_the_one_before() -> None:
    workflow = _workflow("rl", "web_on")
    traces = workflow.stage_runtime_config("select_traces")
    steps = _rubric_steps(workflow)
    inputs, build, heldout = steps["inputs"], steps["build"], steps["heldout_negative"]
    requests, judge, decide, grpo = (
        steps[name] for name in ("requests", "judge", "decide", "grpo_data")
    )
    [graded] = judge["environments"].values()

    assert inputs["traces"] == f"{traces['output_dir']}/traces.jsonl"
    assert build["input_file"] == f"{inputs['output_dir']}/inputs.jsonl"
    assert heldout["input_file"] == f"{build['output_dir']}/internal/normalize/normalized.jsonl"
    assert requests["rubrics"] == decide["rubrics"] == f"{build['output_dir']}/rubrics.jsonl"
    assert requests["build_negatives"] == (
        f"{build['output_dir']}/internal/method/method-input.jsonl"
    )
    assert requests["heldout_negatives"] == heldout["output_file"]
    assert graded["input_data"] == f"{requests['output_dir']}/requests.jsonl"
    assert decide["rollouts"] == (
        f"{judge['output_dir']}/rubric_check/jobs/job-1-analyze-rollouts/outputs"
    )
    assert grpo["rubric_file"] == f"{decide['output_dir']}/kept.jsonl"
    assert grpo["base_rl_file"] == _teacher_environment(workflow)["input_data"]
    assert (grpo["allow_missing_rubrics"], grpo["validation_size"]) == (True, 200)
    assert grpo["expected_answer_format"] == "reference"
    assert decide["rubric_checks"] == grpo["rubric_checks"] == workflow.config["rubric_checks"]


def test_deepseek_writes_the_rubrics_with_the_production_budgets_and_finance_prompts() -> None:
    workflow = _workflow("rl", "web_on")
    steps = _rubric_steps(workflow)
    build, heldout = steps["build"], steps["heldout_negative"]
    production = _workflow_file("rubric-production.yaml")["stages"]["build_rubrics"]

    policy = build["rollout"]["models"]["policy"]
    production_policy = production["rollout"]["models"]["policy"]

    assert build["method"] == heldout["method"] == "openrubric_contrastive"
    assert build["contract_version"] == heldout["contract_version"] == 1
    assert policy == heldout["rollout"]["models"]["policy"] == workflow.config["rubric_model"]
    assert policy["model"] == "/hf_models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    for key in ("container", "num_gpus", "server_nodes", "deployment"):
        assert policy[key] == production_policy[key]
    assert (
        policy["gym_model"]["vllm_serve_kwargs"]["max_model_len"]
        == production_policy["gym_model"]["vllm_serve_kwargs"]["max_model_len"]
    )
    assert build["rollout"]["num_chunks"] == 2
    ranking, generation = build["ranking_rollout"], build["generation_rollout"]
    assert (
        ranking["responses_create_params"]
        == production["ranking_rollout"]["responses_create_params"]
    )
    assert generation["responses_create_params"] == {
        **production["generation_rollout"]["responses_create_params"],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_output_tokens": 49152,
    }
    assert ranking["num_samples_in_parallel"] == generation["num_samples_in_parallel"] == 256
    assert heldout["rollout"] == {
        "models": build["rollout"]["models"],
        **build["rollout"],
        **build["ranking_rollout"],
    }
    assert build["prompt_config"] == "project://prompts/rubric_generation_contrastive.yaml"
    assert build["ranking_prompt_config"] == "project://prompts/rubric_negative.yaml"
    assert heldout["prompt_config"] == "project://prompts/rubric_heldout_negative.yaml"


def test_the_check_grades_with_the_finance_prompts_and_the_self_hosted_deepseek() -> None:
    workflow = _workflow("rl", "web_on")
    steps = _rubric_steps(workflow)
    requests, judge, decide = steps["requests"], steps["judge"], steps["decide"]
    rollout = judge["rollout"]
    server = _teacher_environment(workflow)["gym"]["finance_sec_search_resources_server"]
    finance = server["resources_servers"]["finance_sec_search"]
    policy = rollout["models"]["policy"]

    assert requests["final_answer_prompt"] == finance["judge_prompt_template_fpath"]
    assert requests["rubric_judge_prompt"] == (
        "project://prompts/finance_sec_search_criterion_judge.yaml"
    )
    assert requests["grader_runs"] == 3
    assert policy == workflow.config["rubric_model"]
    assert (policy["deployment"], policy["num_gpus"]) == ("nvflow", 4)
    assert (
        rollout["num_samples_in_parallel"]
        == (policy["gym_model"]["vllm_serve_kwargs"]["max_num_seqs"])
    )
    assert rollout["responses_create_params"] == {
        key: value
        for key, value in finance["judge_responses_create_params"].items()
        if key != "input"
    }
    assert (rollout["num_repeats"], decide["rubric_checks"]) == (1, "must_pass")
    assert judge["output_dir"].endswith("/step-4-rubric-check/trace/1-judge/deepseek-v4.1-flash")


def test_a_pilot_arm_gets_its_own_folders() -> None:
    config = OmegaConf.merge(
        load_config_with_inheritance(WORKFLOWS / "vals11-teacher-rl-web-on.yaml"),
        {"rubric_context": "none", "rubric_records": 100, "rubric_run": "pilot-${rubric_context}"},
    )
    stages = OmegaConf.to_container(config.stages, resolve=True)
    inputs = stages["rubrics"]["substages"]["inputs"]
    judge = stages["rubric_check"]["substages"]["judge"]

    assert (inputs["context"], inputs["max_records"]) == ("none", 100)
    assert inputs["output_dir"].endswith("/step-2-rubric-inputs/pilot-none")
    assert judge["output_dir"].endswith(
        "/step-4-rubric-check/pilot-none/1-judge/deepseek-v4.1-flash"
    )


@pytest.mark.parametrize(("question_set", "dataset"), DATASETS)
def test_each_run_validates_and_writes_its_own_traces(question_set: str, dataset: str) -> None:
    workflow = _workflow(question_set, dataset)
    workflow.validate()
    traces = workflow.stage_runtime_config("select_traces")
    teacher = workflow.config["teacher"]

    assert (traces["dataset"], traces["teacher"]) == (dataset, teacher)
    for folder in (traces["output_dir"], traces["rollouts"]):
        assert f"/workflow-2-teacher/{question_set}/{dataset}/{teacher}/" in folder


def test_rejudge_is_off_and_would_grade_the_teachers_answers_with_deepseek() -> None:
    workflow = _workflow("sft", "web_off")
    teacher = workflow.stage_runtime_config("teacher")
    rejudge = workflow.stage_runtime_config("rejudge")
    judge = rejudge["verification"]["models"]["judge"]

    assert workflow.config["pipeline_stages"] == ["teacher", "select_traces"]
    assert rejudge["rollouts_dir"] == teacher["output_dir"]
    assert rejudge["environments"] == teacher["environments"]
    assert rejudge["output_dir"].endswith("/sft/web_off/kimi-k3.1-pro/rejudge/deepseek-v4.1-flash")
    assert judge["model"] == "private/nemotron/deepseek-ai/deepseek-v4.1-flash"
    assert (judge["model_type"], judge["api_key_env"]) == ("vllm_model", "NVCF_API_KEY")
    assert judge["gym_model"]["uses_reasoning_parser"] is True


def test_kimi_teaches_on_two_nodes() -> None:
    workflow = _workflow("sft", "web_off")
    workflow.validate()
    kimi = workflow.config["teacher_model"]
    traces = workflow.stage_runtime_config("select_traces")

    assert workflow.config["teacher"] == "kimi-k3.1-pro"
    assert kimi["model"] == "/hf_models/Kimi-K3.1-Pro"
    assert kimi["server_nodes"] == 2
    assert kimi["gym_model"]["vllm_serve_kwargs"]["distributed_executor_backend"] == "mp"
    assert "/workflow-2-teacher/sft/web_off/kimi-k3.1-pro/" in traces["output_dir"]


def _planned_tasks(workflow: WorkflowDefinition, stages: list[str], tmp_path: Path) -> list[Any]:
    target = tmp_path / "site.yaml"
    target.write_text("executor: slurm\n")
    binding = TargetBinding.resolve(workflow.cluster, "site")
    graph = WorkflowPlanner(workflow, binding).execution_graph(
        resolve_target(binding, target), stages=stages, live=False
    )
    return [task for stage in graph.stages for task in stage.tasks]


@pytest.mark.requires_nemo
def test_kimis_two_nodes_run_without_ray(tmp_path: Path) -> None:
    tasks = _planned_tasks(_workflow("sft", "web_off"), ["teacher"], tmp_path)
    commands = "\n".join(command.command for task in tasks for command in task.commands)
    servers = [resource for task in tasks for resource in task.resources if resource.nodes > 1]
    collects = [task for task in tasks if "collect-rollouts" in task.name]

    assert "ray start" not in commands
    assert "--distributed-executor-backend mp" in commands
    assert collects
    assert [resource.nodes for resource in servers] == [2] * len(collects)


@pytest.mark.requires_nemo
def test_deepseek_serves_one_node_a_chunk(tmp_path: Path) -> None:
    tasks = _planned_tasks(_workflow("rl", "web_on"), ["rubrics", "rubric_check"], tmp_path)
    gpus = {
        task.name: [resource.gpus_per_node for resource in task.resources if resource.gpus_per_node]
        for task in tasks
    }
    commands = {task.name: "\n".join(c.command for c in task.commands) for task in tasks}
    deepseek = [name for name, counts in gpus.items() if counts == [4]]
    judges = [name for name in commands if "-judge-rubric_check-job-0-collect-rollouts" in name]
    [decide] = [text for name, text in commands.items() if name.endswith("rubric_check-decide")]
    [grpo] = [text for name, text in commands.items() if name.endswith("rubric_check-grpo_data")]

    jobs = _job_groups(tuple(tasks))
    cpu_jobs = [job for job in jobs if not any(gpus[task.name] for task in job)]

    # The wrong answer, the rubric, and the held-out answer, 2 chunks each, and
    # the judge's 3 chunks.
    assert len(deepseek) == 3 * 2 + 3
    assert all("--tokenizer-mode deepseek_v4" in commands[name] for name in deepseek)
    assert len(judges) == 3 and set(judges) <= set(deepseek)
    assert "--rubric_checks must_pass" in decide
    # The CPU steps between the DeepSeek jobs share a job: 4 in the rubrics, and
    # the check's requests before its judge and the rest after.
    assert (len(jobs), len(cpu_jobs)) == (3 * 2 + 3 + 6, 6)
    assert "/opt/nemo_gym_venv/bin" in grpo and "nvfinance.stages.rl.prepare_grpo_data" in grpo
