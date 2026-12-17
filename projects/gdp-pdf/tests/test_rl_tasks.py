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
"""RL training rows: what the trainer's file holds for each form of the task, and its order."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from nvgdp_pdf import rl_tasks
from nvgdp_pdf.sdg import calls

PROJECT = Path(__file__).resolve().parents[1]


def selected_tasks(folder, count=3):
    """Rows as the task-generation `filter` stage writes them (built by the pipeline's own row function)."""
    rows = []
    for number in range(1, count + 1):
        pair = {
            "pair_id": f"{number:016d}",
            "tuple": {},
            "modes": {},
            "document": {
                "sha256": f"sha-{number}",
                "domain": "Finance",
                "pages": 12,
                "document_manifest": f"{folder}/documents/sha-{number}/manifest.json",
                "pdf": f"{folder}/pdfs/report-{number}.pdf",
            },
        }
        criteria = [
            {"criterion": "States the total.", "evidence_pages": [3], "needs_visual": False}
        ]
        candidate = {"request": f"Request {number}", "criteria": criteria}
        rows.append(calls.task_row(pair, candidate, "none", 1))
    path = folder / "selected-tasks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, rows


def written(folder):
    return rl_tasks.read_rows(folder / "train.jsonl")


def test_single_turn_rows_keep_the_task_and_name_the_agent(tmp_path):
    path, tasks = selected_tasks(tmp_path)

    counts = rl_tasks.convert(
        {
            "input": str(path),
            "output_dir": str(tmp_path / "out"),
            "form": "single-turn",
            "decisions": "none",  # what the workflow passes when no decisions file is given
        }
    )

    assert counts == {
        "form": "single-turn",
        "agent": "gdp_pdf_simple_agent",
        "tasks": 3,
        "rows": 3,
        "first_pass": "in_order",
    }
    assert json.loads((tmp_path / "out" / "completion.json").read_text()) == counts
    rows = written(tmp_path / "out")
    assert [set(row) for row in rows] == [
        {"responses_create_params", "verifier_metadata", "agent_ref"}
    ] * 3
    for row, task in zip(rows, tasks, strict=True):
        assert row["agent_ref"] == {"type": "responses_api_agents", "name": "gdp_pdf_simple_agent"}
        assert row["responses_create_params"] == task["responses_create_params"]
        assert row["verifier_metadata"] == task["verifier_metadata"]


def test_opencode_rows_point_at_the_pdf_in_the_sandbox(tmp_path):
    path, tasks = selected_tasks(tmp_path, count=1)

    rl_tasks.convert(
        {
            "input": str(path),
            "output_dir": str(tmp_path / "out"),
            "form": "opencode",
            "documents_dir": str(tmp_path / "pdfs"),
        }
    )

    (row,) = written(tmp_path / "out")
    assert row["agent_ref"]["name"] == "gdp_pdf_opencode"
    text = row["responses_create_params"]["input"][0]["content"][0]["text"]
    assert text == "The document is available at `/workspace/document.pdf`.\n\nRequest 1"
    meta = row["verifier_metadata"]
    assert meta["source_pdf"] == "report-1.pdf"
    assert meta["document_manifest"] == ""
    assert meta["prompt"] == "Request 1"  # the judge sees the request without the sandbox path
    assert meta["criteria"] == tasks[0]["verifier_metadata"]["criteria"]


def test_opencode_refuses_a_pdf_outside_the_documents_folder(tmp_path):
    path, _ = selected_tasks(tmp_path, count=1)
    config = {"input": str(path), "output_dir": str(tmp_path / "out"), "form": "opencode"}

    with pytest.raises(ValueError, match="not inside the documents folder"):
        rl_tasks.convert({**config, "documents_dir": str(tmp_path / "elsewhere")})
    with pytest.raises(ValueError, match="not inside the documents folder"):
        rl_tasks.convert(config)


def test_easy_first_orders_by_the_students_mean_reward(tmp_path):
    path, tasks = selected_tasks(tmp_path, count=4)
    ids = [task["verifier_metadata"]["task_id"] for task in tasks]
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(
        "".join(
            json.dumps({"task_id": task_id, "student_rewards": rewards}) + "\n"
            for task_id, rewards in (
                (ids[0], [0.0, 0.5]),
                (ids[1], [1.0, None, 0.5]),  # an ungraded answer does not count
                (ids[2], None),  # no reward: after the others
                (ids[3], [0.5, 0.5]),
            )
        )
    )

    rl_tasks.convert(
        {
            "input": str(path),
            "output_dir": str(tmp_path / "out"),
            "form": "single-turn",
            "decisions": str(decisions),
        }
    )

    order = [row["verifier_metadata"]["task_id"] for row in written(tmp_path / "out")]
    assert order == [ids[1], ids[3], ids[0], ids[2]]


def test_later_passes_are_shuffled_and_the_first_keeps_its_order(tmp_path):
    path, tasks = selected_tasks(tmp_path, count=8)
    ids = [task["verifier_metadata"]["task_id"] for task in tasks]
    config = {
        "input": str(path),
        "output_dir": str(tmp_path / "out"),
        "form": "single-turn",
        "draws": 20,
        "seed": 7,
    }

    counts = rl_tasks.convert(config)

    order = [row["verifier_metadata"]["task_id"] for row in written(tmp_path / "out")]
    assert counts["tasks"] == 8 and counts["rows"] == 24  # three passes cover 20 draws
    assert order[:8] == ids
    assert sorted(order[8:16]) == sorted(order[16:]) == sorted(ids)
    assert order[8:16] != ids and order[8:16] != order[16:]
    rl_tasks.convert(config)  # the same seed gives the same file
    assert [row["verifier_metadata"]["task_id"] for row in written(tmp_path / "out")] == order


def test_with_a_shuffled_first_pass_every_pass_is_shuffled(tmp_path):
    path, tasks = selected_tasks(tmp_path, count=8)
    ids = [task["verifier_metadata"]["task_id"] for task in tasks]
    config = {
        "input": str(path),
        "output_dir": str(tmp_path / "out"),
        "form": "single-turn",
        "first_pass": "shuffled",
        "draws": 16,
        "seed": 7,
    }

    counts = rl_tasks.convert(config)

    order = [row["verifier_metadata"]["task_id"] for row in written(tmp_path / "out")]
    assert counts["rows"] == 16 and counts["first_pass"] == "shuffled"
    assert sorted(order[:8]) == sorted(order[8:]) == sorted(ids)
    assert order[:8] != ids and order[:8] != order[8:]
    rl_tasks.convert(config)  # the same seed gives the same file
    assert [row["verifier_metadata"]["task_id"] for row in written(tmp_path / "out")] == order
    # `decisions` orders the first pass, so it cannot be given with a shuffled one.
    with pytest.raises(ValueError, match="orders the first pass"):
        rl_tasks.convert({**config, "decisions": str(tmp_path / "decisions.jsonl")})
    with pytest.raises(ValueError, match="Unknown first_pass"):
        rl_tasks.convert({**config, "first_pass": "sorted"})


def test_a_task_the_trainer_cannot_use_is_refused(tmp_path):
    path, tasks = selected_tasks(tmp_path, count=1)
    tasks[0]["verifier_metadata"]["document_manifest"] = ""
    path.write_text(json.dumps(tasks[0]) + "\n")
    config = {"input": str(path), "output_dir": str(tmp_path / "out"), "form": "single-turn"}

    with pytest.raises(ValueError, match="document_manifest"):
        rl_tasks.convert(config)
    with pytest.raises(ValueError, match="Unknown form"):
        rl_tasks.convert({**config, "form": "tools"})


@pytest.mark.parametrize("name", ["grpo", "grpo_opencode"])
def test_the_worker_takes_every_argument_the_rl_workflows_pass(name, tmp_path, monkeypatch, capsys):
    """The `tasks` stage's arguments, as the workflow writes them, on the worker's own command line."""
    workflow = yaml.safe_load((PROJECT / f"workflows/rl/{name}.yaml").read_text())
    arguments = workflow["stages"]["tasks"]["arguments"]
    path, tasks = selected_tasks(tmp_path, count=3)
    values = {
        "input": str(path),
        "output_dir": str(tmp_path / "out"),
        "documents_dir": str(tmp_path),
        "decisions": workflow["decisions"],
        "first_pass": workflow["first_pass"],
        "draws": 6,
    }
    words = ["rl_tasks"]
    for key, value in arguments.items():
        words += [f"--{key}", str(values.get(key, value))]
    assert set(values) <= set(arguments) and workflow["first_pass"] == "shuffled"
    monkeypatch.setattr(sys, "argv", words)
    rl_tasks.main()
    counts = json.loads(capsys.readouterr().out)
    assert counts["tasks"] == 3 and counts["rows"] == 6 and counts["first_pass"] == "shuffled"
