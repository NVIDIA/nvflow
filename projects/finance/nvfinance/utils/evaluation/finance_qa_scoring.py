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
"""Scoring rules for the finance QA judge."""

import re
from collections import Counter
from typing import Any

_NUMBER_ONLY = "Return the final number only."
_NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_RATING = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:(?:my|the|final)\s+)?(?:rating|verdict|score)(?:\s+is)?\s*[:=]?\s*)?"
    r"\[\[([012])\]\][.!]?$",
    re.IGNORECASE,
)


def terminal_rating(text: str, status: str | None) -> tuple[int | None, list[str]]:
    """Read a completed judge's final verdict, including older 'My rating is' replies."""
    if status == "incomplete":
        return None, ["truncated_judge_output"]
    if status not in (None, "completed") or not text.strip():
        return None, ["unparseable_judge_output"]
    lines = text.rstrip().rsplit("\n", 1)
    line = lines[-1].strip().replace("**", "")
    # A judge can repeat its bracketed verdict as a bare digit on the next line.
    echo = line if line in {"0", "1", "2"} else None
    if echo and len(lines) > 1 and lines[0].strip():
        line = lines[0].rstrip().splitlines()[-1].strip().replace("**", "")
    if line.count("[[") > 1:
        return None, ["conflicting_verdicts"]
    match = _RATING.search(line)
    if not match:
        return None, ["no_verdict"]
    if echo and echo != match[1]:
        return None, ["conflicting_verdicts"]
    return int(match[1]), []


def answer_format_compliance(question: str, expected: str, answer: str) -> bool | None:
    """Check number-only output when the policy was explicitly given the adapter's footer."""
    if question.rstrip().split("\n")[-1].strip() != _NUMBER_ONLY:
        return None
    value = answer.strip()
    if expected.strip().casefold() in {"true", "false"}:
        return value.casefold() in {"true", "false"}
    return _NUMBER.fullmatch(value) is not None


def reward_for_rating(rating: int | None, native_reward: float, partial_reward: float) -> float:
    """Preserve a successful Gym rescue and apply the configured reward to a primary partial."""
    return max(native_reward, partial_reward) if rating == 1 else native_reward


def finance_qa_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Count explicitly graded rows, including missing ratings, without reinterpreting older data."""
    ratings: Counter[int | None] = Counter()
    format_checked = 0
    format_compliant = 0
    for repeats in tasks:
        for row in repeats:
            if "judge_rating" in row:
                ratings[row["judge_rating"]] += 1
            if row.get("answer_format_compliant") is not None:
                format_checked += 1
                format_compliant += int(row["answer_format_compliant"])
    metrics: dict[str, Any] = {}
    if ratings:
        for rating, label in ((0, "incorrect"), (1, "partial"), (2, "correct"), (None, "missing")):
            metrics[f"finance_qa/{label}_count"] = ratings[rating]
    if format_checked:
        metrics["finance_qa/format_checked_count"] = format_checked
        metrics["finance_qa/format_compliance_rate"] = format_compliant / format_checked
    return metrics
