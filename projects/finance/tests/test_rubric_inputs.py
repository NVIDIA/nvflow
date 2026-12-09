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
from typing import Any

import pytest
from nvfinance.stages.rl.rubric_inputs import RubricInputsStage
from nvfinance.utils.rl.rubric_inputs import main, rubric_input, write_rubric_inputs

REFERENCE = "Diluted EPS was $4.10 in fiscal 2022, up from $3.60 in fiscal 2021."


def _call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": arguments}}


def _output(call_id: str, results: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"results": results})}


def _trace(uuid: str = "q1", **overrides: Any) -> dict[str, Any]:
    trace = {
        "uuid": uuid,
        "question": "What was Company X's diluted EPS for fiscal 2022?",
        "expected_answer": REFERENCE,
        "question_type": "Numerical Reasoning",
        "current_date": "March 1, 2023",
        "dataset": "web_on",
        "teacher": "kimi-k3.1-pro",
        "opened_later_filing": False,
        "messages": [
            {"role": "user", "content": "What was Company X's diluted EPS for fiscal 2022?"},
            {
                "role": "assistant",
                "content": "<think>\nsearch first\n</think>",
                "tool_calls": [
                    _call("c1", "edgar_search", {"search_query": "Company X 10-K 2022"}),
                    _call("c2", "web_search", {"search_query": "Company X analyst EPS"}),
                ],
            },
            _output("c1", json.dumps([{"formType": "10-K", "ticker": "CX"}])),
            _output("c2", json.dumps([{"title": "Company X preview", "content": "unrelated"}])),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("c3", "parse_html_page", {"url": "https://x", "key": "k"})],
            },
            _output("c3", "SUCCESS: The result has been saved under the key: k"),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("c4", "retrieve_information", {"prompt": "diluted EPS"})],
            },
            _output("c4", "Diluted EPS: fiscal 2022 $4.10; fiscal 2021 $3.60."),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _call("c5", "submit_final_result", {"final_result": "EPS was $4.10."})
                ],
            },
        ],
    }
    trace.update(overrides)
    return trace


def test_a_record_holds_the_question_reference_evidence_and_teacher_answer() -> None:
    record = rubric_input(_trace())

    assert record is not None
    assert (record["id"], record["reference_answer"]) == ("q1", REFERENCE)
    assert record["metadata"] == {
        "question_type": "Numerical Reasoning",
        "current_date": "March 1, 2023",
        "dataset": "web_on",
        "teacher": "kimi-k3.1-pro",
        "prompt": "What was Company X's diluted EPS for fiscal 2022?",
        "teacher_answer": "EPS was $4.10.",
        "evidence_blocks": 3,
    }
    blocks = record["context"].split("\n\n")
    assert (
        blocks[0]
        == "[retrieve_information] diluted EPS\nDiluted EPS: fiscal 2022 $4.10; fiscal 2021 $3.60."
    )
    assert "SUCCESS" not in record["context"]
    assert '[edgar_search] Company X 10-K 2022\n[{"formType": "10-K", "ticker": "CX"}]' in blocks


def test_tool_errors_are_not_evidence() -> None:
    trace = _trace()
    budget = {
        "error": "Time budget exhausted (1951s / 1800s). No further tool calls will be executed."
    }
    trace["messages"][-1:-1] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call("e1", "edgar_search", {"search_query": "Company X 10-K 2023"}),
                _call("e2", "retrieve_information", {"prompt": "basic EPS"}),
                _call("e3", "web_search", {"search_query": "Company X EPS"}),
            ],
        },
        _output("e1", json.dumps(budget)),
        _output("e2", "ERROR: Retrieval LLM returned no output."),
        {"role": "tool", "tool_call_id": "e3", "content": json.dumps({"error": "Timed out."})},
    ]

    record = rubric_input(trace)

    assert record is not None
    assert record["metadata"]["evidence_blocks"] == 3
    assert not any(text in record["context"] for text in ("Time budget", "ERROR", "Timed out"))


def test_evidence_that_does_not_fit_the_budget_is_passed_over() -> None:
    record = rubric_input(_trace(), context_chars=90)

    assert record is not None
    assert record["context"].startswith("[retrieve_information]")
    assert record["metadata"]["evidence_blocks"] == 1


def test_the_no_context_arm_keeps_the_record_without_evidence() -> None:
    record = rubric_input(_trace(), context="none")

    assert record is not None
    assert (record["context"], record["metadata"]["evidence_blocks"]) == ("", 0)
    assert record["metadata"]["teacher_answer"] == "EPS was $4.10."


def test_a_trace_without_a_submitted_answer_has_no_record() -> None:
    trace = _trace()
    trace["messages"] = trace["messages"][:-1]

    assert rubric_input(trace) is None


def test_later_filing_traces_are_skipped_and_max_records_counts_written_records(
    tmp_path: Path,
) -> None:
    traces = [_trace("q1", opened_later_filing=True), _trace("q2"), _trace("q3"), _trace("q4")]

    report = write_rubric_inputs(traces, tmp_path, max_records=2)
    records = [json.loads(line) for line in (tmp_path / "inputs.jsonl").read_text().splitlines()]

    assert [record["id"] for record in records] == ["q2", "q3"]
    assert report["skipped_later_filing"] == 1
    assert (report["traces"], report["records"]) == (3, 2)
    assert json.loads((tmp_path / "report.json").read_text())["records"] == 2


def test_traces_that_opened_the_web_without_web_search_are_skipped(tmp_path: Path) -> None:
    traces = [_trace("q1", opened_web_without_web_search=True), _trace("q2")]

    report = write_rubric_inputs(traces, tmp_path)
    records = [json.loads(line) for line in (tmp_path / "inputs.jsonl").read_text().splitlines()]

    assert [record["id"] for record in records] == ["q2"]
    assert (report["skipped_web_without_web_search"], report["records"]) == (1, 1)


def test_the_command_line_writes_the_inputs(tmp_path: Path) -> None:
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(_trace()) + "\n")

    assert (
        main(["--traces", str(traces), "--output_dir", str(tmp_path / "out"), "--context", "none"])
        == 0
    )
    record = json.loads((tmp_path / "out/inputs.jsonl").read_text())
    assert record["context"] == ""


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"context": "documents"}, "context"),
        ({"context_chars": 0}, "context_chars"),
        ({"max_records": True}, "max_records"),
        ({"surprise": 1}, "surprise"),
    ],
)
def test_the_stage_rejects_bad_options(change: dict[str, Any], message: str) -> None:
    config = {"traces": "/t/traces.jsonl", "output_dir": "/o", **change}

    with pytest.raises(ValueError, match=message):
        RubricInputsStage().validate_config(config)
