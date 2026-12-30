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
"""Tests for the SFT messages converter, which writes the dataset we share."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from nvfinance.utils.sft.messages_converter import convert_record, validate_record


def test_missing_input_file_fails(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nvfinance.utils.sft.messages_converter",
            str(tmp_path / "missing.jsonl"),
            "--output_dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "Input file not found" in result.stdout
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_a_conversation_gets_a_system_message_and_structured_reasoning() -> None:
    record = {
        "messages": [
            {"role": "user", "content": "What was revenue?\n"},
            {"role": "assistant", "content": "<think>Check the 10-K.</think>\n\n$26.9 billion."},
        ],
        "metadata": {"uuid": "u1"},
    }

    converted = convert_record(record, sdg_model="teacher")

    assert converted == {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "What was revenue?"},
            {
                "role": "assistant",
                "reasoning_content": "Check the 10-K.",
                "content": "$26.9 billion.",
            },
        ],
        "metadata": {"uuid": "u1", "sdg_model": "teacher"},
    }
    assert validate_record(converted, 1) == []


def test_the_prompts_system_message_and_separate_thinking_are_kept() -> None:
    record = {
        "messages": [
            {"role": "system", "content": "You are a financial analyst."},
            {"role": "user", "content": "What was revenue?"},
            {"role": "assistant", "content": "$26.9 billion.", "thinking": "Check the 10-K."},
        ],
        "metadata": {"uuid": "u2"},
    }

    assert convert_record(record)["messages"] == [
        {"role": "system", "content": "You are a financial analyst."},
        {"role": "user", "content": "What was revenue?"},
        {"role": "assistant", "reasoning_content": "Check the 10-K.", "content": "$26.9 billion."},
    ]


def test_without_extract_reasoning_the_reply_keeps_its_tags() -> None:
    record = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>why</think>answer\n", "thinking": "why"},
        ],
        "metadata": {"uuid": "u3"},
    }

    assistant = convert_record(record, extract_reasoning_flag=False)["messages"][-1]

    assert assistant == {"role": "assistant", "content": "<think>why</think>answer"}
