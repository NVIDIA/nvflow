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

"""Turn teacher traces into ``rubric.build`` input, one record per traced question.

A record holds the question, its reference answer, and the evidence the teacher
gathered: its tool outputs, each labelled with the tool and its query, the ones
sharing most words and figures with the reference first, up to
``context_chars``. Tool errors, such as timeouts and the time budget running
out, aren't evidence. With ``context`` set to ``none`` a record carries no
evidence. ``metadata`` keeps the question type, its date, the prompt the
teacher received, which the finance judge reads as the question, and the
teacher's submitted answer, which the rubric check grades. A trace that opened a filing
dated after its question is skipped: its evidence can state what the question's
date rules out.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from nvfinance.utils.rl.grounding_verifier import decode_tool_envelope
from nvfinance.utils.sft.select_teacher_traces import FINAL_ANSWER_TOOL
from nvflow.utils.jsonl import iter_jsonl, write_jsonl, write_stats_json

CONTEXT_MODES = ("trace", "none")
CONTEXT_CHARS = 24_000
# parse_html_page only stores a page for retrieve_information to read, and
# answers with a confirmation, not the page.
NO_EVIDENCE_TOOLS = frozenset({FINAL_ANSWER_TOOL, "parse_html_page"})
BLOCK_CHARS = 8_000
LABEL_CHARS = 300
_WORD = re.compile(r"[a-z][a-z'-]{3,}")
_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def teacher_answer(messages: list[dict[str, Any]]) -> str:
    """Return the answer the trace's final ``submit_final_result`` call submitted."""
    for call in (messages[-1].get("tool_calls") if messages else None) or []:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if function.get("name") == FINAL_ANSWER_TOOL and isinstance(arguments, dict):
            answer = arguments.get("final_result")
            if isinstance(answer, str):
                return answer.strip()
    return ""


def last_prompt(messages: list[dict[str, Any]]) -> str:
    """Return the last user message: the finance judge reads it as the question."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _label(name: str, arguments: dict[str, Any]) -> str:
    query = arguments.get("search_query") or arguments.get("prompt")
    if not isinstance(query, str) or not query.strip():
        query = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return f"[{name}] {' '.join(query.split())[:LABEL_CHARS]}"


def _output_text(content: str) -> str:
    """Return a tool output's text, or nothing for an error such as a timeout or the time budget.

    Gym wraps outputs as ``{"results": ...}``, often JSON.
    """
    payload, _ = decode_tool_envelope(content)
    if payload is None:
        return ""
    try:
        parsed: Any = json.loads(payload)
    except json.JSONDecodeError:
        return payload.strip()
    return parsed.strip() if isinstance(parsed, str) else json.dumps(parsed, ensure_ascii=False)


def evidence_blocks(messages: list[dict[str, Any]]) -> list[str]:
    """Return each evidence-bearing tool output as a labelled block, in trace order, once."""
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    blocks: list[str] = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            calls[str(call.get("id") or "")] = (
                str(function.get("name") or ""),
                arguments if isinstance(arguments, dict) else {},
            )
        if message.get("role") != "tool":
            continue
        name, arguments = calls.get(str(message.get("tool_call_id") or ""), ("", {}))
        text = _output_text(str(message.get("content") or ""))
        if not name or name in NO_EVIDENCE_TOOLS or not text:
            continue
        block = f"{_label(name, arguments)}\n{text[:BLOCK_CHARS]}"
        if block not in blocks:
            blocks.append(block)
    return blocks


def _terms(text: str) -> tuple[set[str], set[str]]:
    lowered = text.lower()
    figures = {figure.replace(",", "") for figure in _FIGURE.findall(lowered)}
    return set(_WORD.findall(lowered)), {f for f in figures if sum(c.isdigit() for c in f) > 1}


def build_context(messages: list[dict[str, Any]], reference: str, budget: int) -> list[str]:
    """Return the evidence blocks that fit ``budget``, most relevant to ``reference`` first.

    A block scores one point per word it shares with the reference and three
    per figure; a block that doesn't fit is passed over for later, smaller ones.
    """
    blocks = evidence_blocks(messages)
    words, figures = _terms(reference)

    def score(block: str) -> int:
        block_words, block_figures = _terms(block)
        return len(words & block_words) + 3 * len(figures & block_figures)

    chosen: list[str] = []
    used = 0
    for block in sorted(blocks, key=score, reverse=True):
        cost = len(block) + (2 if chosen else 0)
        if used + cost <= budget:
            chosen.append(block)
            used += cost
    return chosen


def rubric_input(
    trace: dict[str, Any], *, context: str = "trace", context_chars: int = CONTEXT_CHARS
) -> dict[str, Any] | None:
    """Return a trace's ``rubric.build`` record, or None if it lacks a question, reference, or answer."""
    question = str(trace.get("question") or trace.get("problem") or "").strip()
    reference = str(trace.get("expected_answer") or "").strip()
    messages = trace.get("messages") or []
    answer = teacher_answer(messages)
    if not (trace.get("uuid") and question and reference and answer):
        return None
    blocks = build_context(messages, reference, context_chars) if context == "trace" else []
    return {
        "id": str(trace["uuid"]),
        "question": question,
        "reference_answer": reference,
        "context": "\n\n".join(blocks),
        "metadata": {
            "question_type": trace.get("question_type"),
            "current_date": trace.get("current_date"),
            "dataset": trace.get("dataset"),
            "teacher": trace.get("teacher"),
            "prompt": last_prompt(messages) or question,
            "teacher_answer": answer,
            "evidence_blocks": len(blocks),
        },
    }


def write_rubric_inputs(
    traces: Iterable[dict[str, Any]],
    output_dir: Path,
    *,
    context: str = "trace",
    context_chars: int = CONTEXT_CHARS,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Write ``inputs.jsonl`` and ``report.json``; return the report."""
    if context not in CONTEXT_MODES:
        raise ValueError(f"context must be one of {CONTEXT_MODES}")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "traces": 0,
        "records": 0,
        "skipped_later_filing": 0,
        "skipped_web_without_web_search": 0,
        "skipped_incomplete": 0,
    }
    context_lengths: list[int] = []
    with write_jsonl(output_dir / "inputs.jsonl") as inputs:
        for trace in traces:
            if max_records is not None and counts["records"] >= max_records:
                break
            counts["traces"] += 1
            if trace.get("opened_later_filing"):
                counts["skipped_later_filing"] += 1
                continue
            # Pages beyond SEC filings, opened without web search, make evidence a
            # web-off question can't rely on; SFT drops these traces too.
            if trace.get("opened_web_without_web_search"):
                counts["skipped_web_without_web_search"] += 1
                continue
            record = rubric_input(trace, context=context, context_chars=context_chars)
            if record is None:
                counts["skipped_incomplete"] += 1
                continue
            inputs.write(record)
            counts["records"] += 1
            context_lengths.append(len(record["context"]))
    report = {
        **counts,
        "context": context,
        "context_chars": context_chars,
        "max_records": max_records,
        "median_context_chars": statistics.median(context_lengths) if context_lengths else 0,
    }
    write_stats_json(output_dir / "report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--traces", type=Path, required=True, help="a select_traces traces.jsonl")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--context", choices=CONTEXT_MODES, default="trace")
    parser.add_argument("--context_chars", type=int, default=CONTEXT_CHARS)
    parser.add_argument("--max_records", type=int, help="stop after this many records")
    args = parser.parse_args(argv)
    if args.context_chars < 1 or (args.max_records is not None and args.max_records < 1):
        parser.error("--context_chars and --max_records must be positive")
    report = write_rubric_inputs(
        iter_jsonl(args.traces, on_error="raise"),
        args.output_dir,
        context=args.context,
        context_chars=args.context_chars,
        max_records=args.max_records,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
