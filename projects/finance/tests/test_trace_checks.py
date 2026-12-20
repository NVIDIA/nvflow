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
"""Public finance checks work directly on Responses API items."""

import json
from importlib.metadata import PackageNotFoundError

import pytest
from nvfinance.utils.evaluation import trace_analysis, trace_autofa, trace_summary
from nvfinance.utils.evaluation.trace_checks import BuiltinAnalyzer


def _record(output: list) -> dict:
    return {
        "responses_create_params": {
            "input": "What is two plus two?",
            "instructions": "Return one number.",
        },
        "response": {"output": output},
    }


def _pair(
    key: str, *, name: str = "calculator", args: str = '{"a":2, "b":2}', result: str = "4"
) -> list[dict]:
    return [
        {"type": "function_call", "name": name, "call_id": key, "arguments": args},
        {"type": "function_call_output", "call_id": key, "output": result},
    ]


def _assess(output: list, minimum: int = 2) -> dict:
    analyzer = BuiltinAnalyzer({"repeated_tool": {"min_calls": minimum}})
    return analyzer.analyze(_record(output))["repeated_tool"]


def test_serial_repeats_cite_positions_and_ignore_json_key_order() -> None:
    a = _pair("a", result='{"x":1,"y":2}')
    b = _pair("b", args='{"b":2,"a":2}', result='{"y":2, "x":1}')
    output = a + [{"type": "message", "content": "unrelated"}] + b
    result = _assess(output)
    assert result["verdict"] == "observed"
    assert result["event_ids"] == ["output:1", "output:2", "output:4", "output:5"]
    assert _assess(output, 3)["verdict"] == "not_observed"
    assert _assess(output + _pair("c", result='{"x":1,"y":2}'), 3)["verdict"] == "observed"


def test_attributes_hits_to_cited_tools_only() -> None:
    output = _pair("a") + _pair("output:1", name="web_search") + _pair("b")
    assert trace_summary.repeated_tools(
        _record(output), {"repeated_tool": _assess(output)}, positional=True
    ) == {"calculator"}


@pytest.mark.parametrize(
    "output",
    [
        _pair("a") + _pair("b", name="other"),
        _pair("a") + _pair("b", args='{"a":3}'),
        _pair("a") + _pair("b", result="5"),
        _pair("a", name="final_answer") + _pair("b", name="final_answer"),
        _pair("a", result='{"results":"ERROR: timeout"}')
        + _pair("b", result='{"results":"ERROR: timeout"}'),
        _pair("a", result='{"error":"bad input"}') + _pair("b", result='{"error":"bad input"}'),
        [_pair("a")[0], _pair("b")[0], _pair("b")[1], _pair("a")[1]] + _pair("c"),
    ],
)
def test_excludes_parallel_failed_terminal_or_different_calls(output: list) -> None:
    assert _assess(output) == {"verdict": "not_observed", "event_ids": []}


@pytest.mark.parametrize(
    "output",
    [
        [],
        _pair("a")[:1],
        _pair("a")[1:],
        _pair("a") + _pair("a"),
        _pair("a", args="bad-json"),
        _pair("a", result=""),
        _pair(""),
    ],
)
def test_ambiguous_or_incomplete_calls_abstain(output: list) -> None:
    assert _assess(output) == {"verdict": "insufficient_evidence", "event_ids": []}


def test_public_analyzer_needs_no_entry_point_or_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        trace_analysis, "entry_points", lambda **kw: pytest.fail("unexpected lookup")
    )

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(trace_autofa, "distribution", missing)
    analyzer = trace_analysis._load("builtin", {"repeated_tool": {}})
    result = analyzer.analyze(_record(_pair("a") + _pair("b")))
    assert result["repeated_tool"]["verdict"] == "observed"
    with pytest.raises(ValueError, match="AutoFA.git@"):
        trace_analysis._load("builtin", {"OWN-IF": {}})


def test_semantic_checks_reject_unpinned_install(monkeypatch: pytest.MonkeyPatch) -> None:
    class Package:
        def read_text(self, name):
            return '{"vcs_info":{"commit_id":"wrong"}}'

    monkeypatch.setattr(trace_autofa, "distribution", lambda name: Package())
    with pytest.raises(ValueError, match=trace_autofa.AUTOFA_COMMIT):
        BuiltinAnalyzer({"CTX-ST": {}})


def test_semantic_evidence_keeps_local_positions_and_excludes_grading() -> None:
    row = _record(
        _pair("a")
        + [
            {"role": "grader", "content": "private"},
            {"type": "message", "content": [{"text": "Four.", "metadata": "private"}]},
        ]
    )
    row["response"]["usage"] = "private"
    row["reward"] = "private"
    events, positions = trace_autofa._events(row)
    assert positions == ["instructions", "input:1", "output:1", "output:2", "output:4"]
    assert [e["event_ref"]["role"] for e in events] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "private" not in json.dumps(events)
    assert "calculator" in json.dumps(events) and "Four." in json.dumps(events)


def test_public_detectors_with_simulated_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("autofa", reason="Optional worker installation")
    from autofa.taxonomy.models import ProviderResponse
    from autofa.taxonomy.providers import OpenAIProvider

    monkeypatch.setenv("TRACE_JUDGE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "fixture")
    monkeypatch.setenv("TRACE_JUDGE_KEY", "example-only")

    def respond(self, state, questions, **kwargs):
        assert "private grading marker" not in json.dumps(state)
        code = state["detector"]["leaf_code"]
        if code == "TOOL-FN":
            raise RuntimeError("private service error")
        index = 0 if code == "OWN-IF" else 99
        return ProviderResponse(
            "fixture",
            {
                "observation": {
                    "type": "choice",
                    "choice": "observed",
                    "alternatives": [],
                    "rationale": "private",
                },
                "evidence": {
                    "type": "structured",
                    "value": {
                        "evidence_support": "complete",
                        "citations": [
                            {
                                "source_type": "trace_event",
                                "event_ref": index,
                                "artifact_ref": {"artifact_idx": None, "name": None},
                                "claim": "Output format",
                                "evidence": "Return one number.",
                            }
                        ],
                    },
                },
            },
            {"input_tokens": 5},
        )

    monkeypatch.setattr(OpenAIProvider, "evaluate", respond)
    analyzer = BuiltinAnalyzer({"repeated_tool": {}, "OWN-IF": {}, "CTX-ST": {}, "TOOL-FN": {}})
    row = _record(_pair("a") + _pair("b"))
    row["grader"] = "private grading marker"
    findings = analyzer.analyze(row)
    assert findings["repeated_tool"]["verdict"] == "observed"
    assert findings["OWN-IF"]["event_ids"] == ["instructions"]
    assert findings["OWN-IF"]["verdict"] == "observed"
    assert findings["CTX-ST"]["verdict"] == "error"
    assert findings["TOOL-FN"]["verdict"] == "error"
    assert "private" not in json.dumps(findings)
    assert "example-only" not in analyzer.revision
    assert analyzer.analyze(_record([]))["OWN-IF"]["verdict"] == "insufficient_evidence"
