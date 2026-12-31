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

"""Tests for merging datasets' GRPO splits, and the joint RL workflow that does it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from nvfinance.stages.rl.merge_grpo_data import MergeGRPODataStage
from nvfinance.utils.rl.merge_grpo_data import main, merge

from nvflow.core.workflow_definition import load_workflow
from nvflow.execution import PlanningContext, TargetBinding
from nvflow.project import ProjectResolver
from nvflow.stages.data.split_contract import publish_split_marker, validate_split_marker

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
ENV = "finance_sec_search"


def _split(folder: Path, train: list[str], val: list[str]) -> Path:
    split = folder / ENV
    split.mkdir(parents=True)
    for name, questions in (("train.jsonl", train), ("val.jsonl", val)):
        rows = [{"uuid": question, "question": f"{question}?"} for question in questions]
        (split / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    publish_split_marker(split)
    return folder


def _ids(path: Path) -> list[str]:
    return [json.loads(line)["uuid"] for line in path.read_text().splitlines()]


def test_the_merge_keeps_every_datasets_rows_in_their_part(tmp_path: Path) -> None:
    splits = {
        "web_on": _split(tmp_path / "web_on", ["on1", "on2"], ["on3"]),
        "web_off": _split(tmp_path / "web_off", ["off1", "off2", "off3"], ["off4"]),
    }

    report = merge(splits, tmp_path / "out", env_name=ENV, seed=1)

    merged = tmp_path / "out" / ENV
    assert sorted(_ids(merged / "train.jsonl")) == ["off1", "off2", "off3", "on1", "on2"]
    assert sorted(_ids(merged / "val.jsonl")) == ["off4", "on3"]
    assert report == {
        "datasets": {"web_on": {"train": 2, "val": 1}, "web_off": {"train": 3, "val": 1}},
        "train": 5,
        "val": 2,
    }
    assert json.loads((merged / "report.json").read_text()) == report
    assert validate_split_marker(merged)


def test_the_shuffle_repeats_with_its_seed(tmp_path: Path) -> None:
    splits = {
        "web_on": _split(tmp_path / "web_on", [f"on{index}" for index in range(20)], ["on_val"]),
        "web_off": _split(
            tmp_path / "web_off", [f"off{index}" for index in range(20)], ["off_val"]
        ),
    }

    merge(splits, tmp_path / "first", env_name=ENV, seed=3)
    merge(splits, tmp_path / "again", env_name=ENV, seed=3)

    first = _ids(tmp_path / "first" / ENV / "train.jsonl")
    assert first == _ids(tmp_path / "again" / ENV / "train.jsonl")
    assert first != sorted(first, key=lambda question: (question.startswith("off"), question))


def test_a_question_in_two_datasets_fails_the_merge(tmp_path: Path) -> None:
    splits = {
        "web_on": _split(tmp_path / "web_on", ["q1"], ["q2"]),
        "web_off": _split(tmp_path / "web_off", ["q3"], ["q1"]),
    }

    with pytest.raises(ValueError, match="question q1 is in both web_on train and web_off"):
        merge(splits, tmp_path / "out", env_name=ENV, seed=1)


def test_an_incomplete_split_fails_the_merge(tmp_path: Path) -> None:
    web_on = _split(tmp_path / "web_on", ["q1"], ["q2"])
    with (web_on / ENV / "train.jsonl").open("a") as stream:
        stream.write(json.dumps({"uuid": "q3"}) + "\n")

    with pytest.raises(ValueError, match="does not match"):
        merge({"web_on": web_on}, tmp_path / "out", env_name=ENV, seed=1)


def test_the_command_line_merges_the_named_splits(tmp_path: Path) -> None:
    splits = {
        "web_on": str(_split(tmp_path / "web_on", ["on1"], ["on2"])),
        "web_off": str(_split(tmp_path / "web_off", ["off1"], ["off2"])),
    }

    assert main(["--splits", json.dumps(splits), "--output_dir", str(tmp_path / "out")]) == 0
    assert sorted(_ids(tmp_path / "out" / ENV / "val.jsonl")) == ["off2", "on2"]


CONFIG = {
    "splits": {"web_on": "/teacher/web_on/grpo", "web_off": "/teacher/web_off/grpo"},
    "output_dir": "/out/rl-data",
    "seed": 7,
}


def _context(config: dict[str, Any]) -> PlanningContext:
    return PlanningContext(
        stage="rl_data",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test"),
        expname="rl_data",
        run_after=(),
        project_context=ProjectResolver().resolve_reference("finance"),
    )


def test_the_stage_merges_in_one_job() -> None:
    MergeGRPODataStage().validate_config(CONFIG)
    [task] = MergeGRPODataStage().plan(_context(CONFIG)).tasks

    command = task.commands[0].command
    assert "nvfinance.utils.rl.merge_grpo_data" in command
    assert '{"web_on": "/teacher/web_on/grpo", "web_off": "/teacher/web_off/grpo"}' in command
    assert "--seed 7" in command
    assert task.commands[0].container == "nvflow"
    assert {output.path for output in task.outputs} == {
        f"/out/rl-data/{ENV}/{name}"
        for name in ("train.jsonl", "val.jsonl", "report.json", "split.done")
    }


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**CONFIG, "datasets": {}}, "unknown merge_grpo_data stage option"),
        ({**CONFIG, "splits": ["/teacher/web_on/grpo"]}, "splits"),
        ({**CONFIG, "splits": {}}, "splits"),
        ({**CONFIG, "splits": {"web_on": ""}}, "splits"),
        ({**CONFIG, "seed": True}, "seed"),
        ({key: value for key, value in CONFIG.items() if key != "output_dir"}, "output_dir"),
    ],
)
def test_stage_config_fails_closed(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MergeGRPODataStage().validate_config(config)


def test_the_rl_workflow_merges_the_splits_the_teacher_workflows_write() -> None:
    rl_data = load_workflow(WORKFLOWS / "grpo/vals11-rl.yaml").stage_runtime_config("rl_data")
    web_on = load_workflow(WORKFLOWS / "sdg/vals11-teacher-rl-web-on.yaml").stage_runtime_config(
        "rubric_check"
    )["substages"]["grpo_data"]

    assert rl_data["splits"]["web_on"] == web_on["output_dir"]
    assert rl_data["splits"]["web_off"] == web_on["output_dir"].replace(
        "/rl/web_on/", "/rl/web_off/"
    )
