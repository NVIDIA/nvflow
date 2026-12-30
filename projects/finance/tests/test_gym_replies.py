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
from nvfinance.utils.shared.gym_replies import convert, main

from nvflow.stages.sdg.document_grounded.responses_api import render_and_convert


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _requests(rows: Path, prompt: Path) -> list[dict[str, Any]]:
    """Render ``rows`` as the generation's render job does: one request per distinct prompt."""
    rendered = rows.with_name(f"{rows.stem}-rendered.jsonl")
    render_and_convert(rows, rendered, prompt)
    return _read_jsonl(rendered)


def _rollout(
    request: dict[str, Any], text: str, *, reasoning: str = "", repeat: int = 0
) -> dict[str, Any]:
    params = copy.deepcopy(request["responses_create_params"])
    # Gym echoes each request message with keys of its own.
    for message in params["input"]:
        message["type"] = "message"
    output: list[dict[str, Any]] = []
    if reasoning:
        output.append(
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning}]}
        )
    output.append(
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    )
    return {
        "responses_create_params": params,
        "response": {"output": output},
        "reward": 1.0,
        "_ng_task_index": 0,
        "_ng_rollout_index": repeat,
    }


@pytest.fixture
def prompt(tmp_path: Path) -> Path:
    path = tmp_path / "prompt.yaml"
    path.write_text(
        "system: |-\n  You answer finance questions.\nuser: |-\n  Q: {problem}\n", encoding="utf-8"
    )
    return path


def test_each_row_keeps_its_fields_and_gains_its_reply(tmp_path: Path, prompt: Path) -> None:
    rows = _write_jsonl(
        tmp_path / "input.jsonl",
        [{"problem": "a", "uuid": 1}, {"problem": "b", "uuid": 2}],
    )
    first, second = _requests(rows, prompt)
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [_rollout(second, "B"), _rollout(first, "A", reasoning="think")],
    )

    assert convert(rows, prompt, rollouts, tmp_path / "out") == 2

    assert _read_jsonl(tmp_path / "out" / "output.jsonl") == [
        {"problem": "a", "uuid": 1, "generation": "A", "reasoning_content": "think"},
        {"problem": "b", "uuid": 2, "generation": "B"},
    ]


def test_repeats_land_in_one_file_each(tmp_path: Path, prompt: Path) -> None:
    rows = _write_jsonl(tmp_path / "input.jsonl", [{"problem": "a"}])
    (request,) = _requests(rows, prompt)
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [_rollout(request, "second", repeat=1), _rollout(request, "first", repeat=0)],
    )

    convert(rows, prompt, rollouts, tmp_path / "out", num_repeats=2)

    assert _read_jsonl(tmp_path / "out" / "output-rs0.jsonl") == [
        {"problem": "a", "generation": "first"}
    ]
    assert _read_jsonl(tmp_path / "out" / "output-rs1.jsonl") == [
        {"problem": "a", "generation": "second"}
    ]
    assert not (tmp_path / "out" / "output.jsonl").exists()


def test_numbered_files_keep_the_index_of_a_single_reply(tmp_path: Path, prompt: Path) -> None:
    rows = _write_jsonl(tmp_path / "input.jsonl", [{"problem": "a"}])
    (request,) = _requests(rows, prompt)
    rollouts = _write_jsonl(tmp_path / "rollouts.jsonl", [_rollout(request, "only")])

    arguments = ["--input_file", rows, "--prompt_config", prompt, "--rollouts", rollouts]
    main([*map(str, arguments), "--output_dir", str(tmp_path / "out"), "--numbered"])

    assert _read_jsonl(tmp_path / "out" / "output-rs0.jsonl") == [
        {"problem": "a", "generation": "only"}
    ]
    assert not (tmp_path / "out" / "output.jsonl").exists()


def test_rows_that_render_one_prompt_share_its_reply(tmp_path: Path, prompt: Path) -> None:
    rows = _write_jsonl(
        tmp_path / "input.jsonl",
        [{"problem": "same", "uuid": 1}, {"problem": "same", "uuid": 2}],
    )
    (request,) = _requests(rows, prompt)
    rollouts = _write_jsonl(tmp_path / "rollouts.jsonl", [_rollout(request, "S")])

    assert convert(rows, prompt, rollouts, tmp_path / "out") == 2

    assert _read_jsonl(tmp_path / "out" / "output.jsonl") == [
        {"problem": "same", "uuid": 1, "generation": "S"},
        {"problem": "same", "uuid": 2, "generation": "S"},
    ]


def test_a_generation_key_keeps_the_rows_own_generation(tmp_path: Path, prompt: Path) -> None:
    rows = _write_jsonl(tmp_path / "input.jsonl", [{"problem": "a", "generation": "answer"}])
    (request,) = _requests(rows, prompt)
    rollouts = _write_jsonl(tmp_path / "rollouts.jsonl", [_rollout(request, "ANSWERABLE")])

    convert(rows, prompt, rollouts, tmp_path / "out", generation_key="filter_generation")

    assert _read_jsonl(tmp_path / "out" / "output.jsonl") == [
        {"problem": "a", "generation": "answer", "filter_generation": "ANSWERABLE"}
    ]


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "1 of 1 replies are missing"),
        ("stray", "answers no input row"),
        ("repeated", "repeated reply 0"),
    ],
)
def test_a_missing_or_stray_reply_fails(
    tmp_path: Path, prompt: Path, case: str, message: str
) -> None:
    rows = _write_jsonl(tmp_path / "input.jsonl", [{"problem": "a"}])
    (request,) = _requests(rows, prompt)
    (stray,) = _requests(_write_jsonl(tmp_path / "other.jsonl", [{"problem": "other"}]), prompt)
    replies: dict[str, list[dict[str, Any]]] = {
        "missing": [],
        "stray": [_rollout(request, "A"), _rollout(stray, "O")],
        "repeated": [_rollout(request, "A"), _rollout(request, "again")],
    }
    rollouts = _write_jsonl(tmp_path / "rollouts.jsonl", replies[case])

    with pytest.raises(ValueError, match=message):
        convert(rows, prompt, rollouts, tmp_path / "out")
    assert not (tmp_path / "out" / "output.jsonl").exists()
