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
"""Tests for PrepareForSFTStage and the conversations it writes."""

import json
from pathlib import Path

import pytest
from nvfinance.stages.sft.prepare_for_sft import PrepareForSFTStage
from nvfinance.utils.sft.prepare_messages import prepare

CONFIG = {
    "input_dir": "/path/to/input",
    "output_dir": "/path/to/output",
    "prompt_config": "/prompts/sft.yaml",
}


@pytest.mark.parametrize("missing", ["input_dir", "output_dir", "prompt_config"])
def test_validate_config_requires_each_path(missing: str) -> None:
    config = {key: value for key, value in CONFIG.items() if key != missing}

    with pytest.raises(ValueError, match=f"'{missing}' is required"):
        PrepareForSFTStage().validate_config(config)


def test_validate_config_rejects_nemo_skills_settings() -> None:
    config = {**CONFIG, "prepare_data_kwargs": {"ctx_args": "++prompt_config=test"}}

    with pytest.raises(ValueError, match="render_sft_data"):
        PrepareForSFTStage().validate_config(config)


def _row(problem: str, generation: str, **fields: object) -> str:
    return json.dumps({"problem": problem, "generation": generation, **fields}) + "\n"


def test_conversations_fill_the_prompt_and_drop_repeated_pairs(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.yaml"
    prompt.write_text("user: |-\n  Document: {context}\n  Question: {problem}\n", encoding="utf-8")
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "0.jsonl").write_text(
        _row(
            "q1",
            "<think>\nr</think>\n\nA1",
            context="c1",
            reasoning_content="r",
            uuid="u1",
            question_type="ratio",
        )
        + _row("q1", "<think>\nr</think>\n\nA1", context="c1", uuid="u1-copy"),
        encoding="utf-8",
    )
    (chunks / "1.jsonl").write_text(
        _row("q1", "A2", context="c1", uuid="u2")
        + _row("q1", "<think>\nr</think>\n\nA1", uuid="u3"),
        encoding="utf-8",
    )

    assert prepare(chunks, prompt, tmp_path / "out" / "final_result.jsonl") == 2

    records = [
        json.loads(line)
        for line in (tmp_path / "out" / "final_result.jsonl").read_text().splitlines()
    ]
    assert records == [
        {
            "messages": [
                {"role": "user", "content": "Document: c1\nQuestion: q1"},
                {"role": "assistant", "content": "<think>\nr</think>\n\nA1", "thinking": "r"},
            ],
            "question_type": "ratio",
            "metadata": {"uuid": "u1"},
        },
        {
            "messages": [
                {"role": "user", "content": "Document: c1\nQuestion: q1"},
                {"role": "assistant", "content": "A2"},
            ],
            "question_type": None,
            "metadata": {"uuid": "u2"},
        },
    ]


def test_a_system_prompt_opens_each_conversation(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.yaml"
    prompt.write_text("system: Be brief.\nuser: '{problem}'\n", encoding="utf-8")
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "0.jsonl").write_text(_row("q", "a"), encoding="utf-8")

    prepare(chunks, prompt, tmp_path / "final_result.jsonl")

    record = json.loads((tmp_path / "final_result.jsonl").read_text())
    assert [message["role"] for message in record["messages"]] == ["system", "user", "assistant"]
    assert record["messages"][0]["content"] == "Be brief."


def test_a_row_without_its_reply_names_its_file_and_line(tmp_path: Path) -> None:
    prompt = tmp_path / "prompt.yaml"
    prompt.write_text("user: '{problem}'\n", encoding="utf-8")
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "0.jsonl").write_text(
        _row("q", "a") + json.dumps({"problem": "q2"}) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"0\.jsonl: line 2: KeyError\('generation'\)"):
        prepare(chunks, prompt, tmp_path / "final_result.jsonl")
