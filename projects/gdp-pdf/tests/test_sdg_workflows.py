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
"""The task-generation workflows agree with the worker and the run folder's layout: every stage runs an
operation the worker knows, in the folder where the stages after it look."""

import json
import shlex
import sys
from pathlib import Path

import pytest
from nvgdp_pdf.sdg import costs, layout, pipeline
from nvgdp_pdf.sdg import worker as sdg_worker
from omegaconf import OmegaConf

from nvflow import load_workflow
from nvflow.execution import TargetBinding, WorkflowPlanner
from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout

PROJECT = Path(__file__).resolve().parents[1]
WORKFLOWS = ("full", "simple", "smoke")
PROBE = ["sweeps", "confirm", "probe", "score"]
MINING = ["mine", "mine_verify", "mine_grade"]
BASE = ["assign", "author", "verify", "profile", "grade", "filter"]
WORKER_STAGES = (
    "project:nvgdp_pdf.stages:WorkerStage",
    "project:nvgdp_pdf.stages:ServedWorkerStage",
)
# A collection stage: the stage and file it answers, the operation that reads its answers, and the settings
# that say how many answers that operation expects.
COLLECTIONS = {
    "profile": ("verify", "tasks.jsonl", "grade", "student"),
    "probe": ("confirm", "rows.jsonl", "score", "probe"),
}
# Planning a collection stage imports NeMo-Skills, so the plans of the workflows that have one are tested
# where it is installed. The smoke has none: its plan is tested everywhere.
FULL = [pytest.param(name, marks=pytest.mark.requires_nemo) for name in ("full", "simple")]


def definition(name):
    return load_workflow(PROJECT / f"workflows/sdg/{name}.yaml")


def planned(workflow, capsys):
    """The jobs NVFlow plans for the workflow's pipeline stages, on a cluster that need not exist."""
    target = TargetBinding.resolve(workflow.cluster, "planning-cluster")
    tasks = WorkflowPlanner(workflow, target).plan().tasks
    capsys.readouterr()  # the collection stages print what they will collect
    return tasks


def is_worker(options):
    return options["uses"] in WORKER_STAGES


def record_operations(monkeypatch):
    """Let worker.main run without the operations: each call saves the config it would have got."""
    seen = []

    def recorder(config):
        seen.append(config)
        return {"recorded": config["operation"]}

    monkeypatch.setattr(
        sdg_worker, "OPERATIONS", {name: recorder for name in sdg_worker.OPERATIONS}
    )
    monkeypatch.setattr(costs, "install", lambda path, stage: None)
    return seen


@pytest.mark.parametrize("name", WORKFLOWS)
def test_every_pipeline_stage_is_configured_and_waits_only_for_earlier_stages(name):
    config = definition(name).config
    order = config["pipeline_stages"]
    assert len(set(order)) == len(order) and set(order) <= set(config["stages"])
    for position, stage in enumerate(order):
        dependencies = config["stages"][stage]["dependencies"]
        assert set(dependencies) <= set(order[:position]), stage
        # Only the first stage starts at once: every other one reads what a stage before it wrote.
        assert bool(dependencies) == bool(position), stage


@pytest.mark.parametrize("name", [*FULL, "smoke"])
def test_planned_jobs_end_with_the_completion_file_their_worker_writes(
    name, tmp_path, monkeypatch, capsys
):
    """The jobs as NVFlow plans them, three per sharded stage: each worker command, parsed by the worker
    itself, gives a config whose folder holds the completion file the job is declared finished by."""
    workflow = definition(name)
    config = workflow.config
    order, run_dir = config["pipeline_stages"], config["run_dir"]
    assert config["run"]["run_dir"] == run_dir and config["run"]["settings"] == config["settings"]
    assert set(config["run"]) <= set(layout.RUN_KEYS)
    for options in config["stages"].values():
        if "shards" in options:
            options["shards"] = 3
    tasks = planned(workflow, capsys)
    assert list(dict.fromkeys(task.stage for task in tasks)) == order
    stage_of = {task.task_id: task.stage for task in tasks}
    seen, told = record_operations(monkeypatch), []
    local = str(tmp_path / "run")
    for task in tasks:
        options = config["stages"][task.stage]
        # A job waits for jobs of its own stage or of the stages its stage names, and for nothing else.
        upstream = [dependency.upstream for dependency in task.dependencies]
        assert {stage_of[job] for job in upstream} <= {task.stage, *options["dependencies"]}
        for stage in options["dependencies"]:
            if is_worker(options) and is_worker(config["stages"][stage]):
                # ... and for every shard of them: it reads all their folders.
                assert sorted(upstream) == sorted(job for job in stage_of if stage_of[job] == stage)
        if not is_worker(options):
            continue
        [command] = task.commands
        words = shlex.split(command.command.rsplit(" && ", 1)[-1])
        assert words[:3] == ["python3", "-m", "nvgdp_pdf.sdg.worker"]
        arguments = words[3:]
        position = arguments.index("--run") + 1
        assert json.loads(arguments[position]) == config["run"]
        arguments[position] = json.dumps({**config["run"], "run_dir": local})
        monkeypatch.setattr(sys, "argv", ["worker", *arguments])
        sdg_worker.main()
        capsys.readouterr()
        folder = seen[-1]["output_dir"].replace(local, run_dir)
        assert [(output.name, output.path) for output in task.outputs] == [
            ("completion", f"{folder}/completion.json")
        ], task.task_id
        assert task.parameters["log_dir"] == f"{folder}/logs"
        told.append((task.stage, seen[-1].get("shard")))
    # Each shard's worker is told its own share of the stage's work; the other stages run as one job.
    expected = []
    for stage in order:
        if is_worker(config["stages"][stage]) and "shards" in config["stages"][stage]:
            expected += [(stage, [index, 3]) for index in range(3)]
        elif is_worker(config["stages"][stage]):
            expected.append((stage, None))
    assert told == expected
    # The workflow's `settings` reach the worker by name.
    assert seen[-1]["operation"] == "filter"
    assert seen[-1]["settings"] == pipeline.settings(config["settings"])


def test_collection_stages_read_the_rows_before_them_and_write_where_their_grader_reads():
    config = definition("full").config
    run_dir, settings = config["run_dir"], pipeline.settings(config["settings"])
    found = {
        stage: options
        for stage, options in config["stages"].items()
        if options["uses"] == "nemo_gym.collect"
    }
    assert set(found) == {"profile", "probe"}
    assert set(found) == {
        stage for stage, options in config["stages"].items() if not is_worker(options)
    }
    for stage, options in found.items():
        writer, filename, reader, answers = COLLECTIONS[stage]
        [(environment, environment_options)] = options["environments"].items()
        # Its rows are a file the stage before it writes, and that stage is the one it waits for.
        rows = f"{layout.stage_dir(run_dir, writer)}/{filename}"
        assert environment_options["input_data"] == rows
        assert options["dependencies"] == [writer]
        assert options["output_dir"] == f"{run_dir}/{stage}"
        # The grader reads the collection's merged answers, and waits for the collection.
        rollouts = f"{options['output_dir']}/{layout.ROLLOUTS}"
        assert layout.stage_config(reader, config["run"])["rollouts"] == rollouts
        # It is the file NVFlow declares as the collection's answers, whatever the number of chunks.
        analyzed = NativeGymOutputLayout.collection(f"{options['output_dir']}/{environment}")
        assert rollouts == analyzed.analyzed_artifacts.rollouts.as_posix()
        assert config["stages"][reader]["dependencies"] == [stage]
        # Only profile grades inline. Probe answers go to the separate part-by-part scorer.
        assert options["rollout"]["num_repeats"] == settings[answers]["answers"]
        agent = environment_options["gym"]["gdp_pdf_simple_agent"]["responses_api_agents"]
        assert agent["gdp_pdf_agent"]["skip_verification"] is (stage == "probe")
        if stage == "probe":
            assert "judge" not in options["rollout"]["models"]
            assert "judge_servers" not in options["rollout"]
        else:
            judge = options["rollout"]["models"]["judge"]
            assert judge["deployment"] == "nvflow"
            assert judge["model"] == config["stages"]["mine_grade"]["server"]["model"]
            assert layout.stage_config("grade", config["run"])["profile_judge"] == judge["model"]
    # The criteria mined later are graded on the same saved answers.
    mined = layout.stage_config("mine_grade", config["run"])
    assert mined["runtimes"]["judge"]["model"] == config["local_judge"]["model"]
    assert "api_key_name" not in mined["runtimes"]["judge"]
    assert "profile_judge" not in mined
    assert mined["rollouts"] == f"{run_dir}/profile/{layout.ROLLOUTS}"


@pytest.mark.requires_nemo
@pytest.mark.parametrize("name", ("full", "simple"))
def test_planned_collections_leave_the_answers_where_their_grader_reads(name, capsys):
    workflow = definition(name)
    config = workflow.config
    tasks = planned(workflow, capsys)
    stage_of = {task.task_id: task.stage for task in tasks}
    collections = [stage for stage in config["pipeline_stages"] if stage in COLLECTIONS]
    assert collections == (["probe", "profile"] if name == "full" else ["profile"])
    for stage in collections:
        reader = COLLECTIONS[stage][2]
        rollouts = layout.stage_config(reader, config["run"])["rollouts"]
        assert rollouts == f"{config['stages'][stage]['output_dir']}/{layout.ROLLOUTS}"
        commands = [
            command.command for task in tasks if task.stage == stage for command in task.commands
        ]
        assert any(rollouts in command for command in commands), stage
        # The grader's job starts when the collection's jobs have ended.
        [grader] = [task for task in tasks if task.stage == reader]
        assert {stage_of[dependency.upstream] for dependency in grader.dependencies} == {stage}


def switches(config):
    """A workflow's three switches, as its stages are told them."""
    run = config["run"]
    assert run["conditioning"] == {
        "skills": config["skill_conditioning"],
        "failures": config["failure_conditioning"],
    }
    assert run["rubric_extension"] == config["rubric_extension"]
    return config["skill_conditioning"], config["failure_conditioning"], config["rubric_extension"]


def test_the_smoke_runs_the_full_prompt_with_a_hosted_author_and_no_student(capsys):
    workflow = definition("smoke")
    config = workflow.config
    # Skill conditioning needs no student, so it stays on; the two additions that need one are off.
    assert switches(config) == (True, False, False)
    settings = pipeline.settings(config["settings"])
    assert settings["prompts"]["author"] == "generate.yaml"
    hosted = settings["models"]["runtimes"][settings["author"]["runtime"]]
    assert settings["author"]["runtime"] != "author" and hosted["api_key_name"]
    # The filter runs right after the source check, on the criteria that need no student answer.
    assert set(settings["criteria"]["enabled"]) == {"verified", "sized"}
    assert config["stages"]["filter"]["dependencies"] == ["verify"]
    tasks = planned(workflow, capsys)
    assert [task.stage for task in tasks] == ["assign", "author", "verify", "filter"]
    assert all("model" not in task.parameters for task in tasks)  # no job starts a model server
    # The full workflow serves the author on the job's own GPUs.
    served = definition("full").config["stages"]["author"]
    assert config["stages"]["author"]["uses"] == WORKER_STAGES[0]
    assert served["uses"] == WORKER_STAGES[1] and served["server"]["gpus"] == 8


def test_the_full_workflow_has_every_addition_on_and_the_simple_recipe_has_none():
    full, simple = (definition(name).config for name in ("full", "simple"))
    assert switches(full) == (True, True, True)
    assert switches(simple) == (False, False, False)
    # The stage list follows the switches: the probe before the base stages, the mine stages before the filter.
    assert full["pipeline_stages"] == [*PROBE, *BASE[:-1], *MINING, "filter"]
    assert simple["pipeline_stages"] == BASE and simple["run_dir"] != full["run_dir"]
    assert set(simple["stages"]) == set(full["stages"])
    # The simple recipe is the short author prompt, taken as written.
    settings = pipeline.settings(simple["settings"])
    assert settings["prompts"]["author"] == "generate-simple.yaml"
    assert settings["author"]["script_checks"] is False
    assert "sized" not in settings["criteria"]["enabled"]
    # The probe's results are kept in a folder a later run can point at.
    assert full["run"]["probe_dir"] == full["probe_dir"] == f"{full['run_dir']}/probe-cache"

    def neutral(config, stage):
        """A stage's options with the run folder, its place in the order and the switches set aside."""
        options = json.loads(json.dumps(config["stages"][stage]).replace(config["run_dir"], "RUN"))
        del options["dependencies"]
        if "arguments" in options:
            for key in ("conditioning", "rubric_extension", "settings"):
                options["arguments"]["run"].pop(key, None)
        return options

    for stage in simple["pipeline_stages"]:
        assert neutral(simple, stage) == neutral(full, stage), stage


@pytest.mark.parametrize(
    ("skills", "failures", "extension"),
    [(s, f, e) for s in (True, False) for f in (True, False) for e in (True, False)],
)
def test_each_switch_can_be_turned_off_with_its_stages(skills, failures, extension):
    """The keys of a private workflow as the header of full.yaml and docs/sdg.md give them: the switches,
    and for an addition with stages of its own the stage list and the one dependency that changes."""
    order = [*(PROBE if failures else []), *BASE[:-1], *(MINING if extension else []), "filter"]
    private = {
        "skill_conditioning": skills,
        "failure_conditioning": failures,
        "rubric_extension": extension,
        "pipeline_stages": order,
        "stages": {
            "assign": {"dependencies": ["score"] if failures else []},
            "filter": {"dependencies": ["mine_grade"] if extension else ["grade"]},
        },
    }
    base = OmegaConf.load(PROJECT / "workflows/sdg/full.yaml")
    config = OmegaConf.to_container(OmegaConf.merge(base, private), resolve=True)
    assert switches(config) == (skills, failures, extension)
    for position, stage in enumerate(order):
        dependencies = config["stages"][stage]["dependencies"]
        assert set(dependencies) <= set(order[:position]) and bool(dependencies) == bool(position)
    # Every stage of the list gets a config, and the stages left out are refused by name.
    for stage in order:
        if is_worker(config["stages"][stage]):
            layout.stage_config(stage, config["run"])
    for stage in (*PROBE, *MINING):
        if stage not in order and stage != "probe":
            with pytest.raises(ValueError, match="out of pipeline_stages"):
                layout.stage_config(stage, config["run"])
    name = pipeline.conditioned_on(config["run"]["conditioning"])
    assert layout.stage_config("author", config["run"])["conditioned_on"] == name
    assert ("needs" in layout.stage_config("filter", config["run"])) == extension


@pytest.mark.requires_nemo
@pytest.mark.parametrize("name", ["profile_shared", "simple", "full"])
def test_profiles_share_one_judge_and_grade_inline(name, capsys) -> None:
    workflow = definition(name)
    tasks = planned(workflow, capsys)
    collect, analyze = [task for task in tasks if task.stage == "profile"]
    [grade] = [task for task in tasks if task.stage == "grade"]
    assert [dep.upstream for dep in grade.dependencies] == [analyze.task_id]
    if name == "full":
        [mine_grade] = [task for task in tasks if task.stage == "mine_grade"]
        assert mine_grade.parameters["model"] == workflow.config["run"]["profile_judge"]
        assert mine_grade.parameters["server_gpus"] == 4
        assert mine_grade.parameters["server_type"] == "vllm"
    if name == "profile_shared":
        assert not collect.dependencies
        assert len(tasks) == 3
    assert [dep.upstream for dep in analyze.dependencies] == [collect.task_id]
    assert [resource.role.split("-")[-2:] for resource in collect.resources] == [
        ["0", "policy"],
        ["1", "policy"],
        ["judge", "0"],
    ]
    assert sum(r.nodes * r.gpus_per_node for r in collect.resources) == 12
    clients = [c.command for c in collect.commands if "skip_verification=" in c.command]
    assert len(clients) == 2
    for command in clients:
        assert (
            workflow.config["stages"]["profile"]["environments"]["gdp_pdf"]["input_data"] in command
        )
        assert "skip_verification=false" in command
        assert 'judge_model_server.name="judge_model"' in command
        assert "judge_model.responses_api_models.vllm_model.base_url=" in command


@pytest.mark.requires_nemo
@pytest.mark.parametrize("name", ["simple", "full"])
def test_four_profile_chunks_use_two_judges_without_changing_repeats(name, capsys) -> None:
    workflow = definition(name)
    rollout = workflow.config["stages"]["profile"]["rollout"]
    rollout.update(num_chunks=4, judge_servers=2)
    assert rollout["num_repeats"] == 4
    first, second, analyze = [t for t in planned(workflow, capsys) if t.stage == "profile"]
    for group in (first, second):
        assert sum(r.role.endswith("-policy") for r in group.resources) == 2
        assert sum(r.role.endswith("-judge-0") for r in group.resources) == 1
    assert {dep.upstream for dep in analyze.dependencies} == {first.task_id, second.task_id}
