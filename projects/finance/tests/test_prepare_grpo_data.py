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

import json
from pathlib import Path
from typing import Any, cast

import pytest
from nvfinance.stages.rl.prepare_grpo_data import (
    PrepareRubricGRPODataStage,
    build_grpo_data_command,
    prepare_grpo_data,
)

from nvflow.execution import PlanningContext, TargetBinding
from nvflow.stages.data.split_contract import validate_split_marker


def _rubric_row(record_id: str, question: str, reference: str) -> dict[str, object]:
    return {
        "id": record_id,
        "question": question,
        "reference_answer": reference,
        "rubric_method": "simple",
        "rubric": [
            {
                "id": "R1",
                "type": "fact",
                "criterion": f"States {reference}",
                "severity": 3,
                "must_pass": True,
                "evidence_summary": "",
            }
        ],
    }


def test_grpo_handoff_joins_each_rubric_to_its_own_question(tmp_path: Path) -> None:
    """A template contributes shape only; every answer must come from its own row."""
    rubric_file = tmp_path / "rubrics.jsonl"
    rubric_file.write_text(
        "\n".join(
            json.dumps(_rubric_row(f"q{index}", f"Question {index}?", f"Answer {index}"))
            for index in range(4)
        )
        + "\n"
    )
    template_file = tmp_path / "template.jsonl"
    template_file.write_text(
        json.dumps(
            {
                "uuid": "template",
                "problem": "Template question?",
                "question": "Template question?",
                "prompt": "Instructions\nQuestion:\nTemplate question?\n",
                "expected_answer": "Template answer",
                "responses_create_params": {"input": []},
                "metadata": {"reference_answer": "Template answer", "source_split": "train"},
            }
        )
        + "\n"
    )

    stats = prepare_grpo_data(
        rubric_file=rubric_file,
        output_dir=tmp_path / "grpo",
        template_rl_file=template_file,
        validation_size=1,
    )
    assert stats == {"rubrics": 4, "records": 4, "train": 3, "val": 1, "with_as_of_date": 0}

    split = tmp_path / "grpo" / "finance_sec_search"
    marker = cast(dict[str, Any], validate_split_marker(split))
    assert marker["train"]["rows"] == 3
    assert marker["validation"]["rows"] == 1
    rows = [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (split / name).read_text().splitlines()
    ]
    assert {row["uuid"] for row in rows} == {"q0", "q1", "q2", "q3"}
    for row in rows:
        index = row["uuid"].removeprefix("q")
        spec = json.loads(row["expected_answer"])
        assert spec["reference_answer"] == f"Answer {index}"
        assert row["metadata"]["reference_answer"] == f"Answer {index}"
        assert row["problem"] == f"Question {index}?"
        assert row["metadata"]["source_split"] == "train"
        assert json.loads(row["rubric"]) == [
            {
                "operator": "correctness",
                "criteria": f"States Answer {index}",
                "modifiers": {"severity": 3, "category": "must_pass"},
            }
        ]


def test_reference_rows_train_with_binary_scaled_and_rubric_rewards(tmp_path: Path) -> None:
    rubric = _rubric_row("q1", "Question 1?", "Answer 1")
    rubric["rubric"] = [
        *cast(list[dict[str, object]], rubric["rubric"]),
        {"id": "R2", "criterion": "Notes the prior year", "severity": 1, "must_pass": False},
    ]
    rubrics = [_rubric_row("q0", "Question 0?", "Answer 0"), rubric]
    (tmp_path / "rubrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rubrics))
    base = [
        {
            "uuid": f"q{index}",
            "question": f"Question {index}?",
            "expected_answer": f"Answer {index}",
        }
        for index in range(3)
    ]
    (tmp_path / "base.jsonl").write_text("".join(json.dumps(row) + "\n" for row in base))

    prepare_grpo_data(
        rubric_file=tmp_path / "rubrics.jsonl",
        output_dir=tmp_path / "grpo",
        base_rl_file=tmp_path / "base.jsonl",
        validation_size=1,
        allow_missing_rubrics=True,
        expected_answer_format="reference",
    )

    split = tmp_path / "grpo" / "finance_sec_search"
    [row] = [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (split / name).read_text().splitlines()
        if json.loads(line)["uuid"] == "q1"
    ]
    assert row["expected_answer"] == "Answer 1"
    assert json.loads(row["rubric"]) == [
        {
            "operator": "correctness",
            "criteria": "States Answer 1",
            "modifiers": {"severity": 3, "category": "must_pass"},
        }
    ]

    prepare_grpo_data(
        rubric_file=tmp_path / "rubrics.jsonl",
        output_dir=tmp_path / "every",
        base_rl_file=tmp_path / "base.jsonl",
        validation_size=1,
        allow_missing_rubrics=True,
        expected_answer_format="reference",
        rubric_checks="all",
    )
    rows = [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (tmp_path / "every/finance_sec_search" / name).read_text().splitlines()
    ]
    [row] = [row for row in rows if row["uuid"] == "q1"]
    assert [check["modifiers"] for check in json.loads(row["rubric"])] == [
        {"severity": 3, "category": "must_pass"},
        {"severity": 1, "category": "must_pass"},
    ]


def test_a_rubric_with_no_must_pass_criterion_is_refused(tmp_path: Path) -> None:
    ungated = _rubric_row("q0", "Question 0?", "Answer 0")
    cast(list[dict[str, object]], ungated["rubric"])[0]["must_pass"] = False
    rubrics = [ungated, _rubric_row("q1", "Question 1?", "Answer 1")]
    (tmp_path / "rubrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rubrics))
    base = [
        {
            "uuid": f"q{index}",
            "question": f"Question {index}?",
            "expected_answer": f"Answer {index}",
        }
        for index in range(2)
    ]
    (tmp_path / "base.jsonl").write_text("".join(json.dumps(row) + "\n" for row in base))

    with pytest.raises(ValueError, match="'q0' has no criterion that gates its reward"):
        prepare_grpo_data(
            rubric_file=tmp_path / "rubrics.jsonl",
            output_dir=tmp_path / "grpo",
            base_rl_file=tmp_path / "base.jsonl",
            validation_size=1,
            expected_answer_format="reference",
        )


def test_each_row_carries_its_current_date_as_its_as_of_date(tmp_path: Path) -> None:
    rubrics = [
        _rubric_row(f"q{index}", f"Question {index}?", f"Answer {index}") for index in range(3)
    ]
    (tmp_path / "rubrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rubrics))
    base = [
        {
            "uuid": f"q{index}",
            "question": f"Question {index}?",
            "expected_answer": f"Answer {index}",
        }
        for index in range(3)
    ]
    base[0]["current_date"] = "March 01, 2024"
    base[1]["current_date"] = "2021-03-10"
    (tmp_path / "base.jsonl").write_text("".join(json.dumps(row) + "\n" for row in base))

    stats = prepare_grpo_data(
        rubric_file=tmp_path / "rubrics.jsonl",
        output_dir=tmp_path / "grpo",
        base_rl_file=tmp_path / "base.jsonl",
        validation_size=1,
    )

    split = tmp_path / "grpo" / "finance_sec_search"
    rows = {
        row["uuid"]: row
        for name in ("train.jsonl", "val.jsonl")
        for row in map(json.loads, (split / name).read_text().splitlines())
    }
    assert {uuid: row.get("as_of_date") for uuid, row in rows.items()} == {
        "q0": "2024-03-01",
        "q1": "2021-03-10",
        "q2": None,
    }
    assert stats["with_as_of_date"] == 2
    assert json.loads((split / "rubric_data_audit.json").read_text())["with_as_of_date"] == 2

    base[2]["current_date"] = "someday"
    (tmp_path / "base.jsonl").write_text("".join(json.dumps(row) + "\n" for row in base))
    with pytest.raises(ValueError, match="Unreadable current_date 'someday'"):
        prepare_grpo_data(
            rubric_file=tmp_path / "rubrics.jsonl",
            output_dir=tmp_path / "unreadable",
            base_rl_file=tmp_path / "base.jsonl",
            validation_size=1,
        )


def test_grpo_handoff_stage_validation_command_and_plan() -> None:
    config = {
        "rubric_file": "/out/rubrics.jsonl",
        "base_rl_file": "/data/train.jsonl",
        "output_dir": "/out/step-3-grpo-data",
        "env_name": "finance_sec_search",
        "allow_missing_rubrics": True,
    }
    stage = PrepareRubricGRPODataStage()
    stage.validate_config(config)
    command = build_grpo_data_command(config)
    assert "nvfinance.stages.rl.prepare_grpo_data" in command
    assert "--env_name finance_sec_search" in command
    assert command.endswith("--allow-missing-rubrics")
    command = build_grpo_data_command(
        {**config, "expected_answer_format": "reference", "rubric_checks": "all"}
    )
    assert "--expected_answer_format reference" in command and "--rubric_checks all" in command
    with pytest.raises(ValueError, match="expected_answer_format"):
        stage.validate_config({**config, "expected_answer_format": "json"})
    with pytest.raises(ValueError, match="rubric_checks"):
        stage.validate_config({**config, "rubric_checks": "some"})

    context = PlanningContext(
        stage="prepare_grpo",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test-cluster"),
        expname="rubric-smoke-prepare-grpo",
        run_after=(),
    )
    execution = stage.execution(context)
    assert execution.disposition == "executable"
    assert execution.tasks
    assert all(task.commands for task in execution.tasks)

    with pytest.raises(ValueError, match="base_rl_file or template_rl_file"):
        stage.validate_config({"rubric_file": "/out/rubrics.jsonl", "output_dir": "/out"})
