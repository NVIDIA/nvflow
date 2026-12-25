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
"""Write the evaluation's scores as Markdown and JSON from NeMo Gym's graded answers.

The grading stage of workflows/eval calls this once the judge has graded every answer. It refuses to report
when an answer is missing or graded twice, when tasks have different numbers of answers, or when more than
one judge graded the run. Every answer counts, failed and cut-off ones included.

usage: python -m nvgdp_pdf.eval_report <graded answers> <task rows> <output dir> [--expected-repeats N]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def identities(rows: list[dict[str, Any]]) -> Counter[tuple[Any, Any]]:
    return Counter((row["_ng_task_index"], row["_ng_rollout_index"]) for row in rows)


def summarize(
    inputs: list[dict[str, Any]],
    scored: list[dict[str, Any]],
    metrics: dict[str, Any],
    expected_repeats: int | None = None,
) -> dict[str, Any]:
    expected, actual = identities(inputs), identities(scored)
    if not expected or expected != actual or any(count != 1 for count in actual.values()):
        raise SystemExit(
            f"Incomplete or duplicate grades: {len(scored)}/{len(inputs)}. Grade the rest first."
        )
    repeats = Counter(row["_ng_task_index"] for row in inputs)
    if len(set(repeats.values())) != 1:
        raise SystemExit("Tasks have different numbers of answers.")
    attempts = next(iter(repeats.values()))
    if expected_repeats is not None and attempts != expected_repeats:
        raise SystemExit(f"Expected {expected_repeats} answers per task, found {attempts}.")
    judges = {
        (evaluation["response"]["model"], evaluation["chat_create_params"].get("reasoning_effort"))
        for row in scored
        for evaluation in row.get("criterion_evaluations") or []
        if evaluation.get("response")
    }
    if len(judges) > 1:
        raise SystemExit("More than one judge graded this run; grade it again with one.")
    scores = metrics["agent_metrics"]
    prefix = f"pass@1[avg-of-{attempts}]"
    if (
        f"{prefix}/all_pass" not in scores
    ):  # one answer per task may be reported without the average
        prefix = "pass@1"
    statuses = Counter(row["response"].get("status") for row in scored)
    return {
        "tasks": len(repeats),
        "answers_per_task": attempts,
        "answers": len(scored),
        "judge": [value for value in next(iter(judges), ()) if value],
        "all_criteria_passed": scores[f"{prefix}/all_pass"],
        "mean_criterion_pass": scores[f"{prefix}/mean_criterion_pass"],
        "failed_answers": statuses["failed"],
        "cut_off_answers": statuses["incomplete"],
    }


def markdown(summary: dict[str, Any]) -> str:
    judge = ", ".join(summary["judge"]) or "no judge call: every answer was empty"
    lines = [
        "# GDP.pdf evaluation",
        "",
        f"{summary['tasks']} tasks, {summary['answers_per_task']} answers each; "
        f"{summary['answers']} answers graded. Judge: {judge}.",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| Answers that pass every criterion | {summary['all_criteria_passed']:.2f}% |",
        f"| Mean share of criteria passed | {summary['mean_criterion_pass']:.2f}% |",
        f"| Failed answers (counted as zero) | {summary['failed_answers']} |",
        f"| Cut-off answers (graded as they are) | {summary['cut_off_answers']} |",
        "",
        "These are benchmark scores only when the tasks are the full GDP.pdf set.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rollouts", type=Path, help="graded answers")
    parser.add_argument("inputs", type=Path, help="task rows as NeMo Gym ran them")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--expected-repeats", type=int)
    arguments = parser.parse_args()
    # NeMo Gym has already scored each criterion and averaged over the answers.
    metrics_path = arguments.rollouts.with_name(arguments.rollouts.stem + "_aggregate_metrics.json")
    (metrics,) = json.loads(metrics_path.read_text())
    summary = summarize(
        read_rows(arguments.inputs),
        read_rows(arguments.rollouts),
        metrics,
        arguments.expected_repeats,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    (arguments.output_dir / "scores.md").write_text(markdown(summary))
    print(arguments.output_dir / "scores.md")


if __name__ == "__main__":
    main()
