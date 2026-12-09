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

"""Check generated rubrics with the RL judge before they become rewards.

``requests`` writes the judge's Gym rows for every rubric and the four answers
it is graded on: the reference answer and the teacher's answer, which must earn
the reward, and the synthetic negative the rubric was built against and a
held-out incomplete answer, which must not. Each answer is graded both ways the
finance environment rewards it in GRPO, with the prompt the teacher received as
the question:

- ``reward_mode: rubric``: every criterion is a check, judged on its own
  ``grader_runs`` times with finance_agent_v2's rubric judge, which scores it 1
  or 0, and decided by a strict majority of the replies that give a score. An
  answer earns the reward only when every gating check passes, the gates being
  the must-pass criteria alone or every criterion;
- ``reward_mode: binary``, the final-answer check: the judge grades the answer
  against the reference answer alone, and only ``[[2]]`` earns the reward.

``decide`` reads each reply as the environment does, keeps the rubrics whose
answers pass or fail the ``--rubric_checks`` gates as required, and reports
the rewards side by side.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from nvfinance.utils.sft.select_teacher_traces import INPUTS, ROLLOUT_INDEX, ROLLOUTS, TASK_INDEX
from nvflow.utils.jsonl import iter_jsonl, write_jsonl, write_stats_json

CANDIDATES = ("reference", "teacher", "build_negative", "heldout_negative")
MUST_PASS = frozenset({"reference", "teacher"})
FULL_CREDIT = 2
CORRECTNESS = "correctness"
FINAL_ANSWER = "final_answer"
# Which criteria gate the rubric-mode reward, and whether an answer passes those
# gates under each choice.
RUBRIC_CHECKS = {"must_pass": "rubric_must_pass", "all": "rubric_all"}
REWARDS = (*RUBRIC_CHECKS.values(), "final_answer")
_RATING = re.compile(r"\[\[(\d+)\]\]")
# format_verification needs a verifier on every row. Its reward only tracks
# progress; decide reads each reply as the finance environment does.
VERIFIERS = {
    FINAL_ANSWER: {
        "type": "string_match",
        "expected_markers": ["[[2]]"],
        "patterns": [r"\[\[\d+\]\]"],
    },
    CORRECTNESS: {
        "type": "string_match",
        "expected_markers": ['"score": 1'],
        "patterns": [r'"score"\s*:\s*[01]'],
    },
}


def gates(rubric: Iterable[Mapping[str, Any]], *, criteria: str = "must_pass") -> list[bool]:
    """Return which criteria gate the reward: ``must_pass`` ones, or ``all``."""
    if criteria not in RUBRIC_CHECKS:
        raise ValueError(f"criteria must be one of {sorted(RUBRIC_CHECKS)}")
    return [criteria == "all" or bool(item.get("must_pass")) for item in rubric]


def rubric_checks(
    rubric: Iterable[Mapping[str, Any]], *, criteria: str = "must_pass"
) -> list[dict[str, Any]]:
    """Return a rubric as ``reward_mode: rubric`` correctness checks.

    Each check carries its criterion's severity as its weight, in
    finance_agent_v2's rubric format, and the gates of ``criteria`` are its
    ``must_pass`` category: the criteria an answer is wrong without, or all.
    """
    items = list(rubric)
    return [
        {
            "operator": CORRECTNESS,
            "criteria": str(item["criterion"]).strip(),
            "modifiers": {
                "severity": item["severity"],
                **({"category": "must_pass"} if gate else {}),
            },
        }
        for item, gate in zip(items, gates(items, criteria=criteria), strict=True)
    ]


def judge_template(path: Path) -> str:
    """Return the ``judge_prompt_template`` of a finance final-answer judge prompt file."""
    template = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("judge_prompt_template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{path} has no judge_prompt_template")
    return template


def rubric_template(path: Path) -> str:
    """Return the ``rubric_judge_prompt_template`` of a rubric-mode judge prompt file."""
    template = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get(
        "rubric_judge_prompt_template"
    )
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{path} has no rubric_judge_prompt_template")
    return template.strip()


def judge_prompt(template: str, question: str, expected_answer: str, answer: str) -> str:
    """Fill the final-answer judge prompt as the environment does, neutralizing ratings in the answer."""
    return (
        template.replace("{question}", question)
        .replace("{expected_answer}", expected_answer)
        .replace("{generated_answer}", _RATING.sub(r"[\1]", answer))
    )


def rubric_messages(
    template: str, question: str, criterion: str, answer: str
) -> list[dict[str, str]]:
    """Fill the rubric-mode judge prompt for one criterion as the environment does."""
    prompt = (
        template.replace("{question}", question)
        .replace("{generated_answer}", answer)
        .replace("{criterion}", criterion)
    )
    return [{"role": "user", "content": prompt}]


def last_rating(text: str) -> int | None:
    """Return the last ``[[N]]`` in a judge reply, or None when it has none."""
    ratings = _RATING.findall(text or "")
    return int(ratings[-1]) if ratings else None


def _json_objects(text: str) -> list[str]:
    """Return the top-level ``{...}`` spans of ``text``, in order, skipping braces in strings."""
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start : index + 1])
    return spans


def grader_result(text: str) -> int | None:
    """Return a rubric-mode reply's score, as the environment reads it, or None without one.

    The score is the integer 0 or 1 of the reply's last JSON object with a ``score``.
    The environment asks again when a reply has none; here the reply casts no vote.
    """
    if not text or not text.strip():
        return None
    for blob in reversed(_json_objects(text)):
        try:
            payload = json.loads(blob)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict) or "score" not in payload:
            continue
        score = payload["score"]
        if isinstance(score, int) and not isinstance(score, bool) and score in (0, 1):
            return score
        return None
    return None


def majority(votes: Iterable[int]) -> int | None:
    """Return the strict majority of a criterion's votes, as the environment decides, or None."""
    cast = list(votes)
    return int(sum(cast) * 2 > len(cast)) if cast else None


def _answers(path: Path) -> dict[str, str]:
    """Map each method-preparation record's id to its rejected answer."""
    return {
        str(row["id"]): str(row["rejected_answer"])
        for row in iter_jsonl(path, on_error="raise")
        if isinstance(row.get("rejected_answer"), str) and row["rejected_answer"].strip()
    }


def _row(
    record_id: str, candidate: str, kind: str, check: int, run: int, messages: list[dict[str, str]]
) -> dict[str, Any]:
    return {
        "id": f"{record_id}:{candidate}:{kind}:{check}:{run}",
        "rubric_id": record_id,
        "candidate": candidate,
        "kind": kind,
        "check": check,
        "run": run,
        "responses_create_params": {"input": messages},
        "verifier": VERIFIERS[kind],
    }


def build_requests(
    rubrics: Iterable[dict[str, Any]],
    build_negatives: dict[str, str],
    heldout_negatives: dict[str, str],
    *,
    final_answer: str,
    rubric_judge: str,
    grader_runs: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return the judge's Gym rows for every rubric, and counts of what was requested.

    Every criterion is judged, so ``decide`` can count the must-pass criteria
    alone or all of them; a row's ``check`` is its criterion's place in the rubric.
    """
    rows: list[dict[str, Any]] = []
    missing: Counter[str] = Counter()
    count = criteria = must_pass = 0
    for record in rubrics:
        count += 1
        rubric_id = str(record["id"])
        metadata = record.get("metadata") or {}
        reference = str(record["reference_answer"]).strip()
        answers = {
            "reference": reference,
            "teacher": metadata.get("teacher_answer"),
            "build_negative": build_negatives.get(rubric_id),
            "heldout_negative": heldout_negatives.get(rubric_id),
        }
        question = str(metadata.get("prompt") or record["question"])
        checks = rubric_checks(record["rubric"], criteria="all")
        criteria += len(checks)
        must_pass += sum(bool(item.get("must_pass")) for item in record["rubric"])
        for candidate in CANDIDATES:
            answer = answers[candidate]
            if not isinstance(answer, str) or not answer.strip():
                missing[candidate] += 1
                continue
            prompt = [
                {"role": "user", "content": judge_prompt(final_answer, question, reference, answer)}
            ]
            rows.append(_row(rubric_id, candidate, FINAL_ANSWER, 0, 0, prompt))
            for index, check in enumerate(checks):
                messages = rubric_messages(rubric_judge, question, check["criteria"], answer)
                for run in range(grader_runs):
                    rows.append(_row(rubric_id, candidate, CORRECTNESS, index, run, messages))
    report = {
        "rubrics": count,
        "criteria": criteria,
        "must_pass_criteria": must_pass,
        "grader_runs": grader_runs,
        "requests": len(rows),
        "missing": dict(missing),
    }
    return rows, report


def _final_answer_text(response: Any) -> str | None:
    """The text the final-answer judge is read from: the last content of a finished final message."""
    if not isinstance(response, dict) or response.get("incomplete_details"):
        return None
    output = response.get("output") or []
    if not output or not isinstance(output[-1], dict) or output[-1].get("type") != "message":
        return None
    content = output[-1].get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content or not isinstance(content[-1], dict):
        return None
    text = content[-1].get("text")
    return text if isinstance(text, str) else None


def _grader_text(response: Any) -> str:
    """The text a rubric-mode reply is read from: every message's text, joined."""
    if not isinstance(response, dict):
        return ""
    return "".join(
        part["text"]
        for item in response.get("output") or []
        if isinstance(item, dict) and item.get("type") == "message"
        for part in item.get("content") or []
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def judge_votes(rollouts_dir: Path) -> dict[tuple[str, str, str, int], list[int | None]]:
    """Map each graded (rubric, candidate, kind, check) to its replies' votes.

    A rubric-mode vote is the reply's score, 1 or 0; a final-answer vote is the
    judge's last rating. Either is None when the reply has none. Each request
    must have one reply.
    """
    rows: dict[str, dict[str, Any]] = {}
    requests: set[str] = set()
    for row in iter_jsonl(rollouts_dir / INPUTS, on_error="raise"):
        rows[json.dumps(row[TASK_INDEX], sort_keys=True)] = row
        requests.add(_reply_key(row))
    mismatch = f"{rollouts_dir}: the judge's replies don't match its requests one to one"
    replied: set[str] = set()
    votes: dict[tuple[str, str, str, int], list[int | None]] = defaultdict(list)
    for rollout in iter_jsonl(rollouts_dir / ROLLOUTS, on_error="raise"):
        key = _reply_key(rollout)
        if key not in requests or key in replied:
            raise ValueError(mismatch)
        replied.add(key)
        row = rows[json.dumps(rollout[TASK_INDEX], sort_keys=True)]
        kind = str(row["kind"])
        response = rollout.get("response")
        if kind == FINAL_ANSWER:
            text = _final_answer_text(response)
            vote = None if text is None else last_rating(text)
        else:
            vote = grader_result(_grader_text(response))
        votes[(str(row["rubric_id"]), str(row["candidate"]), kind, int(row["check"]))].append(vote)
    if replied != requests:
        raise ValueError(mismatch)
    return votes


def _reply_key(row: Mapping[str, Any]) -> str:
    """Name one judge reply: its request's task and repeat."""
    return json.dumps([row.get(TASK_INDEX), row.get(ROLLOUT_INDEX)], sort_keys=True)


def _all_pass(results: list[int | None]) -> int | None:
    return None if not results or None in results else int(all(results))


def rewards(
    record: Mapping[str, Any], votes: Mapping[tuple[str, str, str, int], list[int | None]]
) -> dict[str, dict[str, int | None]]:
    """Return each candidate's rewards, None for one the judge left unresolved."""
    rubric_id = str(record["id"])
    must_pass = gates(record["rubric"])
    graded: dict[str, dict[str, int | None]] = {}
    for candidate in CANDIDATES:
        results: list[int | None] = []
        for index in range(len(must_pass)):
            ballots = votes.get((rubric_id, candidate, CORRECTNESS, index))
            results.append(majority(vote for vote in ballots or [] if vote is not None))
        # The environment asks again for a rating the judge didn't give.
        final_votes = votes.get((rubric_id, candidate, FINAL_ANSWER, 0)) or [None]
        graded[candidate] = {
            "rubric_must_pass": _all_pass(
                [result for result, gate in zip(results, must_pass, strict=True) if gate]
            ),
            "rubric_all": _all_pass(results),
            "final_answer": (
                None if final_votes[-1] is None else int(final_votes[-1] == FULL_CREDIT)
            ),
        }
    return graded


def verdict(
    graded: Mapping[str, Mapping[str, int | None]], *, reward: str = "rubric_must_pass"
) -> tuple[bool, list[str]]:
    """Return whether a rubric is kept, and the reasons it isn't.

    With ``reward``, the reference and teacher answers must earn the reward and
    the negatives must not; an answer the judge left unresolved counts against
    the rubric.
    """
    reasons = []
    for candidate in CANDIDATES:
        value = (graded.get(candidate) or {}).get(reward)
        if value is None:
            reasons.append(f"{candidate}: unresolved")
        elif bool(value) != (candidate in MUST_PASS):
            reasons.append(f"{candidate}: reward {value}")
    return not reasons, reasons


def decide(
    rubrics: Iterable[dict[str, Any]],
    votes: Mapping[tuple[str, str, str, int], list[int | None]],
    output_dir: Path,
    *,
    rubric_checks_kind: str = "must_pass",
) -> dict[str, Any]:
    """Write ``kept.jsonl``, ``verdicts.jsonl`` and ``report.json``; return the report."""
    if rubric_checks_kind not in RUBRIC_CHECKS:
        raise ValueError(f"rubric_checks_kind must be one of {sorted(RUBRIC_CHECKS)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    by_type: dict[str, Counter[str]] = defaultdict(Counter)
    by_reward: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    agreement: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    keepable: Counter[str] = Counter()
    kept_checks: list[int] = []
    outcome = {
        (1, 1): "both",
        (1, 0): "rubric_only",
        (0, 1): "final_answer_only",
        (0, 0): "neither",
    }
    with (
        write_jsonl(output_dir / "kept.jsonl") as kept_stream,
        write_jsonl(output_dir / "verdicts.jsonl") as verdict_stream,
    ):
        for record in rubrics:
            question_type = str((record.get("metadata") or {}).get("question_type") or "unknown")
            graded = rewards(record, votes)
            checks = {kind: sum(gates(record["rubric"], criteria=kind)) for kind in RUBRIC_CHECKS}
            verdicts = {kind: verdict(graded, reward=name) for kind, name in RUBRIC_CHECKS.items()}
            for kind, (keepable_on, _) in verdicts.items():
                keepable[kind] += keepable_on
            keep, reasons = verdicts[rubric_checks_kind]
            for candidate, values in graded.items():
                for name in REWARDS:
                    value = values[name]
                    by_reward[candidate][name]["unresolved" if value is None else str(value)] += 1
                final = values["final_answer"]
                for name in RUBRIC_CHECKS.values():
                    if values[name] is not None and final is not None:
                        agreement[name][candidate][outcome[(values[name], final)]] += 1
            by_type[question_type]["rubrics"] += 1
            by_type[question_type]["kept"] += keep
            verdict_stream.write(
                {
                    "id": str(record["id"]),
                    "question_type": question_type,
                    "checks": checks,
                    "rewards": graded,
                    "kept": keep,
                    "reasons": reasons,
                }
            )
            if keep:
                kept_stream.write(record)
                kept += 1
                kept_checks.append(checks[rubric_checks_kind])
    total = sum(counter["rubrics"] for counter in by_type.values())
    report = {
        "rubrics": total,
        "rubric_checks": rubric_checks_kind,
        "kept": kept,
        "keep_rate": round(kept / total, 4) if total else 0.0,
        "keepable_by_rubric_checks": dict(keepable),
        "rewards": {
            candidate: {name: dict(counter) for name, counter in values.items()}
            for candidate, values in by_reward.items()
        },
        "rubric_vs_final_answer": {
            name: {candidate: dict(counter) for candidate, counter in values.items()}
            for name, values in agreement.items()
        },
        "by_question_type": {
            question_type: {**counter, "keep_rate": round(counter["kept"] / counter["rubrics"], 4)}
            for question_type, counter in sorted(by_type.items())
        },
        "kept_median_checks": statistics.median(kept_checks) if kept_checks else 0,
    }
    write_stats_json(output_dir / "report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    requests = commands.add_parser("requests", help="write the judge's Gym rows")
    requests.add_argument("--rubrics", type=Path, required=True, help="rubric.build's rubrics")
    requests.add_argument("--build_negatives", type=Path, required=True)
    requests.add_argument("--heldout_negatives", type=Path, required=True)
    requests.add_argument(
        "--final_answer_prompt",
        type=Path,
        required=True,
        help="the finance environment's final-answer judge prompt file",
    )
    requests.add_argument(
        "--rubric_judge_prompt",
        type=Path,
        required=True,
        help="the finance environment's rubric-mode judge prompt file",
    )
    requests.add_argument("--grader_runs", type=int, default=3)
    requests.add_argument("--output_dir", type=Path, required=True)
    decision = commands.add_parser("decide", help="keep the rubrics the judge's replies support")
    decision.add_argument("--rubrics", type=Path, required=True, help="rubric.build's rubrics")
    decision.add_argument(
        "--rollouts", type=Path, required=True, help="the judge's analyzed outputs"
    )
    decision.add_argument("--output_dir", type=Path, required=True)
    decision.add_argument("--rubric_checks", choices=sorted(RUBRIC_CHECKS), default="must_pass")
    args = parser.parse_args(argv)

    rubrics = list(iter_jsonl(args.rubrics, on_error="raise"))
    if args.command == "requests":
        if args.grader_runs < 1:
            parser.error("--grader_runs must be at least 1")
        rows, report = build_requests(
            rubrics,
            _answers(args.build_negatives),
            _answers(args.heldout_negatives),
            final_answer=judge_template(args.final_answer_prompt),
            rubric_judge=rubric_template(args.rubric_judge_prompt),
            grader_runs=args.grader_runs,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with write_jsonl(args.output_dir / "requests.jsonl") as stream:
            for row in rows:
                stream.write(row)
        write_stats_json(args.output_dir / "report.json", report)
    else:
        report = decide(
            rubrics,
            judge_votes(args.rollouts),
            args.output_dir,
            rubric_checks_kind=args.rubric_checks,
        )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
