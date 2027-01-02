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

"""Tests for the nemo_rl.render_sft_data stage and its worker."""

from __future__ import annotations

import json
import os
import re
import sys
import types
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pytest

from nvflow.execution import PlanningContext, TargetBinding
from nvflow.stages.nemo_rl import render_sft_data_worker
from nvflow.stages.nemo_rl.render_sft_data import RenderSFTDataStage
from nvflow.stages.nemo_rl.render_sft_data_worker import (
    ChatTemplate,
    UnrenderableRecordError,
    convert,
    main,
    rendered_record,
    template_input,
)

TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
END = 1_000_000


def _call(index: int, arguments: Any = '{"query": "10-K"}') -> dict[str, Any]:
    return {
        "id": f"call-{index}",
        "type": "function",
        "function": {"name": "search", "arguments": arguments},
    }


def _record(
    arguments: Any = '{"query": "10-K"}', *, reasoning: str = "Search first."
) -> dict[str, Any]:
    """A question, one turn of two parallel calls, their results and the answer."""
    return {
        "messages": [
            {"role": "system", "content": "Answer the question."},
            {"role": "user", "content": "What was revenue?"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": reasoning,
                "tool_calls": [_call(1, arguments), _call(2)],
            },
            {"role": "tool", "tool_call_id": "call-1", "name": "search", "content": "$5B."},
            {"role": "tool", "tool_call_id": "call-2", "name": "search", "content": "$4B."},
            {"role": "assistant", "content": "Revenue was $5B.", "reasoning_content": "Found it."},
        ],
        "tools": TOOLS,
        "metadata": {"uuid": "q1"},
    }


class GroupingTemplate:
    """Renders as Super's template does: back-to-back tool results share one
    turn, a turn without reasoning shows an empty thinking block, and
    ``<|im_end|>`` is one special token."""

    special_ids = frozenset({END})
    assistant_end = "<|im_end|>"

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        generation: bool = False,
    ) -> str:
        text = f"<|im_start|>system\n{json.dumps(tools)}<|im_end|>\n" if tools else ""
        for index, message in enumerate(messages):
            role = message["role"]
            if role == "tool":
                if messages[index - 1]["role"] != "tool":
                    text += "<|im_start|>user\n"
                text += f"<tool_response>\n{message['content']}\n</tool_response>\n"
                if index + 1 == len(messages) or messages[index + 1]["role"] != "tool":
                    text += "<|im_end|>\n"
            elif role == "assistant":
                reasoning = message.get("reasoning_content")
                think = f"<think>\n{reasoning}\n</think>\n" if reasoning else "<think></think>\n"
                calls = "".join(
                    f"<tool_call>{call['function']['name']}</tool_call>\n"
                    for call in message.get("tool_calls") or []
                )
                text += f"<|im_start|>assistant\n{think}{message['content']}{calls}"
                text += f"{self.assistant_end}\n"
            else:
                text += f"<|im_start|>{role}\n{message['content']}<|im_end|>\n"
        if generation:
            text += "<|im_start|>assistant\n<think>\n"
        return text

    def encode(self, text: str) -> list[int]:
        return [self._id(piece) for piece in re.findall(r"<\|im_end\|>|.", text, re.DOTALL)]

    @staticmethod
    def _id(piece: str) -> int:
        return END if piece == "<|im_end|>" else len(piece) * 1000 + ord(piece[-1])


class HistoryTruncatingTemplate(GroupingTemplate):
    """Shows only the last assistant turn's reasoning, as some templates do."""

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        *,
        generation: bool = False,
    ) -> str:
        last = max(
            index for index, message in enumerate(messages) if message["role"] == "assistant"
        )
        shown = [
            message if index == last else {**message, "reasoning_content": None}
            for index, message in enumerate(messages)
        ]
        return super().render(shown, tools, generation=generation)


class BoundaryMergingTemplate(GroupingTemplate):
    """Encodes a newline and the character after it as one token."""

    def encode(self, text: str) -> list[int]:
        return [self._id(piece) for piece in re.findall(r"<\|im_end\|>|\n.|.", text, re.DOTALL)]


class OpenTurnTemplate(GroupingTemplate):
    """Ends assistant turns with plain text instead of a special token."""

    assistant_end = "</turn>"


def _write(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_arguments_become_objects_and_a_message_without_text_gets_empty_content() -> None:
    record = _record()
    converted = template_input(record)

    calling = converted["messages"][2]
    assert calling["content"] == ""
    assert calling["reasoning_content"] == "Search first."
    assert calling["tool_calls"][0]["function"] == {
        "name": "search",
        "arguments": {"query": "10-K"},
    }
    assert converted["messages"][3:] == record["messages"][3:]
    assert converted["tools"] == TOOLS
    assert converted["metadata"] == {"uuid": "q1"}
    assert record["messages"][2]["content"] is None
    assert record["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"query": "10-K"}'


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "broken",
    [_record("[1]"), {"messages": [{"content": "no role"}], "metadata": {"uuid": "q2"}}],
)
def test_a_record_that_cannot_render_names_its_line(
    tmp_path: Path, broken: dict[str, Any], workers: int
) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(_record()) + "\n\n" + json.dumps(broken) + "\n")

    with pytest.raises(SystemExit, match=r"train\.jsonl: line 3: "):
        convert(
            source,
            tmp_path / "out.jsonl",
            template=GroupingTemplate(),
            max_tokens=10**6,
            workers=workers,
        )


def test_processes_write_what_one_process_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long = _record()
    long["messages"][3]["content"] = "$5B. " * 500
    records = [
        {**record, "metadata": {"uuid": f"q{index}"}}
        for index, record in enumerate([_record(), _record(reasoning=""), long] * 5)
    ]
    source = _write(tmp_path / "train.jsonl", *records)
    monkeypatch.setattr(render_sft_data_worker, "BATCH_PER_WORKER", 2)

    serial = convert(
        source, tmp_path / "serial.jsonl", template=GroupingTemplate(), max_tokens=1000
    )
    forked = convert(
        source, tmp_path / "forked.jsonl", template=GroupingTemplate(), max_tokens=1000, workers=3
    )

    assert serial[0]["dropped"] == {"too_long": 5}
    assert serial[0]["untrained_turns"] == 5
    assert forked == serial
    assert (tmp_path / "forked.jsonl").read_text() == (tmp_path / "serial.jsonl").read_text()


def _die(record: dict[str, Any]) -> dict[str, Any]:
    os._exit(1)


def test_a_worker_that_dies_fails_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write(tmp_path / "train.jsonl", _record())
    monkeypatch.setattr(render_sft_data_worker, "_render_in_worker", _die)

    with pytest.raises(BrokenProcessPool):
        convert(
            source, tmp_path / "out.jsonl", template=GroupingTemplate(), max_tokens=1000, workers=2
        )


def test_a_rendered_record_joins_back_into_one_render_of_the_conversation() -> None:
    template = GroupingTemplate()
    record = template_input(_record())

    rendered, tokens, untrained = rendered_record(record, template)

    full = template.render(record["messages"], TOOLS)
    turns = rendered["messages"]
    assert [turn["role"] for turn in turns] == ["user", "assistant", "user", "assistant"]
    assert "".join(turn["content"] for turn in turns) == full.removesuffix("\n")
    assert turns[0]["content"].endswith("<|im_start|>assistant\n<think>\n")
    assert turns[1]["content"] == (
        "Search first.\n</think>\n<tool_call>search</tool_call>\n"
        "<tool_call>search</tool_call>\n<|im_end|>"
    )
    assert turns[2]["content"] == (
        "\n<|im_start|>user\n<tool_response>\n$5B.\n</tool_response>\n"
        "<tool_response>\n$4B.\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    assert turns[3]["content"] == "Found it.\n</think>\nRevenue was $5B.<|im_end|>"
    assert tokens == len(template.encode(full.removesuffix("\n")))
    assert untrained == 0
    assert rendered["metadata"] == {"uuid": "q1"}


def test_a_turn_without_reasoning_stays_context() -> None:
    template = GroupingTemplate()
    record = template_input(_record(reasoning=""))

    rendered, _, untrained = rendered_record(record, template)

    turns = rendered["messages"]
    assert [turn["role"] for turn in turns] == ["user", "assistant"]
    assert "<think></think>\n<tool_call>search</tool_call>" in turns[0]["content"]
    assert turns[1]["content"] == "Found it.\n</think>\nRevenue was $5B.<|im_end|>"
    assert untrained == 1


@pytest.mark.parametrize(
    ("template", "record", "reason"),
    [
        (HistoryTruncatingTemplate(), _record(), "history_rerendered"),
        (BoundaryMergingTemplate(), _record(), "turn_splits_a_token"),
        (OpenTurnTemplate(), _record(), "turn_left_open"),
        (
            GroupingTemplate(),
            {**_record(reasoning=""), "messages": _record(reasoning="")["messages"][:5]},
            "no_trained_turn",
        ),
    ],
)
def test_records_that_cannot_render_as_turns_are_dropped(
    template: GroupingTemplate, record: dict[str, Any], reason: str
) -> None:
    with pytest.raises(UnrenderableRecordError) as dropped:
        rendered_record(template_input(record), template)

    assert dropped.value.reason == reason


def test_records_nemo_rl_would_not_train_on_are_dropped_and_listed(tmp_path: Path) -> None:
    template = GroupingTemplate()
    _, length, _ = rendered_record(template_input(_record(reasoning="")), template)
    source = _write(tmp_path / "train.jsonl", _record(reasoning=""), _record())

    stats, dropped = convert(
        source, tmp_path / "out.jsonl", template=template, max_tokens=length + 1
    )

    assert {key: stats[key] for key in ("records", "written", "dropped")} == {
        "records": 2,
        "written": 1,
        "dropped": {"too_long": 1},
    }
    assert (stats["assistant_turns"], stats["untrained_turns"]) == (2, 1)
    assert stats["tokens"]["max"] > length
    assert dropped == [{"line": 2, "reason": "too_long", "metadata": {"uuid": "q1"}}]
    [kept] = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [turn["role"] for turn in kept["messages"]] == ["user", "assistant"]


def test_max_records_renders_the_first_records_only(tmp_path: Path) -> None:
    records = [{**_record(), "metadata": {"uuid": f"q{index}"}} for index in range(3)]
    source = _write(tmp_path / "train.jsonl", *records)

    stats, _ = convert(
        source, tmp_path / "out.jsonl", template=GroupingTemplate(), max_tokens=10**6, max_records=2
    )

    assert (stats["records"], stats["written"]) == (2, 2)
    kept = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [record["metadata"]["uuid"] for record in kept] == ["q0", "q1"]


def test_the_chat_template_loads_and_renders_as_nemo_rl_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    calls: list[tuple[Any, ...]] = []

    class AddedToken:
        def __init__(self, special: bool) -> None:
            self.special = special

    class Tokenizer:
        chat_template = "the tokenizer's own"
        all_special_ids = [7]
        # Like Gemma 3's <end_of_turn>, 106 is special but not a named special token.
        added_tokens_decoder = {7: AddedToken(True), 106: AddedToken(True), 200: AddedToken(False)}

        def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            calls.append((self.chat_template, messages, kwargs))
            return "rendered"

        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
            calls.append(("encode", text, kwargs))
            return {"input_ids": [1, 2, 3]}

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Tokenizer:
            loaded.append((path, kwargs))
            return Tokenizer()

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    template_file = tmp_path / "chat_template.jinja"
    template_file.write_text("{{ messages }}")
    messages = template_input(_record())["messages"]

    template = ChatTemplate(
        "/models/super",
        chat_template=str(template_file),
        chat_template_kwargs={"enable_thinking": True},
    )

    assert template.special_ids == frozenset({7, 106})
    assert template.render(messages, TOOLS, generation=True) == "rendered"
    assert template.render(messages, []) == "rendered"
    assert template.encode("text") == [1, 2, 3]
    assert loaded == [("/models/super", {"trust_remote_code": True})]
    [(used, rendered, kwargs), (_, _, without_tools), encoding] = calls
    assert used == "{{ messages }}"
    assert rendered == messages
    assert kwargs == {
        "tools": TOOLS,
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
    }
    assert without_tools["tools"] is None
    assert without_tools["add_generation_prompt"] is False
    assert encoding == ("encode", "text", {"add_special_tokens": False})


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> list[tuple[str, Any]]:
    loaded: list[tuple[str, Any]] = []

    def chat_template(tokenizer: str, **kwargs: Any) -> GroupingTemplate:
        loaded.append((tokenizer, kwargs))
        return GroupingTemplate()

    monkeypatch.setattr(render_sft_data_worker, "ChatTemplate", chat_template)
    main(
        [
            *("--train", str(tmp_path / "train.jsonl")),
            *("--validation", str(tmp_path / "validation.jsonl")),
            *("--output_dir", str(tmp_path / "out"), "--tokenizer", "/models/super"),
            *flags,
        ]
    )
    return loaded


def test_main_renders_both_splits_and_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "train.jsonl", _record(), _record(), _record())
    _write(tmp_path / "validation.jsonl", _record())

    loaded = _main(
        tmp_path,
        monkeypatch,
        *("--chat_template", "/models/super/t.jinja"),
        *("--chat_template_kwargs", '{"enable_thinking": true}'),
        *("--max_tokens", "100000", "--max_records", "2", "--workers", "2"),
    )

    assert loaded == [
        (
            "/models/super",
            {
                "chat_template": "/models/super/t.jinja",
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )
    ]
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert (
        report["max_tokens"],
        report["max_records"],
        report["max_dropped_share"],
        report["workers"],
    ) == (100000, 2, 0.05, 2)
    assert (report["train"]["written"], report["validation"]["written"]) == (2, 1)
    assert len((tmp_path / "out/train.jsonl").read_text().splitlines()) == 2
    assert (tmp_path / "out/dropped.jsonl").read_text() == ""


def test_main_fails_above_the_dropped_share_after_writing_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "train.jsonl", _record(reasoning=""))
    _write(tmp_path / "validation.jsonl", _record())

    with pytest.raises(SystemExit, match="train leaves 1 of 2 assistant turns untrained"):
        _main(tmp_path, monkeypatch, "--max_tokens", "100000", "--max_dropped_share", "0.4")

    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["train"]["untrained_turns"] == 1


def test_main_fails_when_a_split_keeps_nothing_and_lists_the_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "train.jsonl", _record())
    _write(tmp_path / "validation.jsonl", _record())

    with pytest.raises(SystemExit, match="no train record is left; no validation record is left"):
        _main(tmp_path, monkeypatch, "--max_tokens", "10")

    dropped = [
        json.loads(line) for line in (tmp_path / "out/dropped.jsonl").read_text().splitlines()
    ]
    assert [(row["split"], row["line"], row["reason"]) for row in dropped] == [
        ("train", 1, "too_long"),
        ("validation", 1, "too_long"),
    ]


CONFIG = {
    "train": "/sft/train.jsonl",
    "validation": "/sft/validation.jsonl",
    "output_dir": "/out/rendered/",
    "tokenizer": "/models/super",
    "chat_template": "/models/super/chat_template.jinja",
    "chat_template_kwargs": {"enable_thinking": True},
    "max_tokens": 262144,
    "max_records": None,
}


def _context(config: dict[str, Any]) -> PlanningContext:
    return PlanningContext(
        stage="rendered_sft_data",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test"),
        expname="rendered_sft_data",
        run_after=(),
    )


def test_the_stage_renders_in_one_cpu_job_with_the_nemo_rl_python() -> None:
    RenderSFTDataStage().validate_config(CONFIG)
    [task] = RenderSFTDataStage().plan(_context(CONFIG)).tasks

    [command] = task.commands
    assert (command.container, command.runtime_role) == ("nemo-rl", "nemo-rl")
    assert not any(resource.gpus_per_node for resource in task.resources)
    assert "NRL_PYTHON=/opt/nemo_rl_venv/bin/python" in command.command
    assert "$NRL_PYTHON -m nvflow.stages.nemo_rl.render_sft_data_worker " in command.command
    for flag in (
        "--train /sft/train.jsonl",
        "--validation /sft/validation.jsonl",
        "--output_dir /out/rendered",
        "--tokenizer /models/super",
        "--chat_template /models/super/chat_template.jinja",
        """--chat_template_kwargs '{"enable_thinking": true}'""",
        "--max_tokens 262144",
    ):
        assert flag in command.command
    assert "--max_records" not in command.command
    assert "--max_dropped_share" not in command.command
    assert {output.path for output in task.outputs} == {
        "/out/rendered/train.jsonl",
        "/out/rendered/validation.jsonl",
        "/out/rendered/dropped.jsonl",
        "/out/rendered/report.json",
    }


def test_a_smoke_run_and_a_drop_limit_reach_the_worker() -> None:
    config = {**CONFIG, "max_records": 64, "max_dropped_share": 0.1}
    RenderSFTDataStage().validate_config(config)
    [task] = RenderSFTDataStage().plan(_context(config)).tasks

    assert "--max_records 64" in task.commands[0].command
    assert "--max_dropped_share 0.1" in task.commands[0].command


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**CONFIG, "max_length": 8}, r"unknown nemo_rl\.render_sft_data option"),
        ({key: value for key, value in CONFIG.items() if key != "validation"}, "validation"),
        ({key: value for key, value in CONFIG.items() if key != "tokenizer"}, "tokenizer"),
        ({**CONFIG, "output_dir": "/sft"}, "would overwrite"),
        ({**CONFIG, "chat_template": ""}, "chat_template"),
        ({**CONFIG, "chat_template_kwargs": ["enable_thinking"]}, "chat_template_kwargs"),
        ({key: value for key, value in CONFIG.items() if key != "max_tokens"}, "max_tokens"),
        ({**CONFIG, "max_tokens": True}, "max_tokens"),
        ({**CONFIG, "max_records": 0}, "max_records"),
        ({**CONFIG, "max_dropped_share": 1.5}, "max_dropped_share"),
        ({**CONFIG, "max_dropped_share": True}, "max_dropped_share"),
    ],
)
def test_stage_config_fails_closed(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RenderSFTDataStage().validate_config(config)
