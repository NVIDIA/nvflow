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
from nvfinance.stages.rl.rubric_check import RubricCheckRequestsStage, RubricDecisionStage
from nvfinance.utils.rl.rubric_check import (
    build_requests,
    decide,
    grader_result,
    judge_template,
    judge_votes,
    main,
    majority,
    rubric_checks,
    rubric_messages,
    rubric_template,
    verdict,
)

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
FINAL_ANSWER = "Q: {question}\nREF: {expected_answer}\nA: {generated_answer}"
RUBRIC_JUDGE = "{question}|{criterion}|{generated_answer}"
RUBRIC = [
    {
        "id": "R1",
        "criterion": "States diluted EPS of $4.10 for fiscal 2022",
        "severity": 3,
        "must_pass": True,
    },
    {"id": "R2", "criterion": "Notes the rise from €3.60", "severity": 1, "must_pass": False},
    {"id": "R3", "criterion": "Says EPS rose 14%", "severity": 2, "must_pass": True},
]
PROMPT = "You are a finance agent.\nQuestion:\nWhat was Company X's diluted EPS?"
EARNS = {"reference": 1, "teacher": 1, "build_negative": 0, "heldout_negative": 0}


def _rubric(rubric_id: str = "q1", **metadata: Any) -> dict[str, Any]:
    return {
        "id": rubric_id,
        "question": "What was Company X's diluted EPS?",
        "reference_answer": "Diluted EPS was $4.10. ",
        "rubric": RUBRIC,
        "metadata": {
            "question_type": "Numerical Reasoning",
            "prompt": PROMPT,
            "teacher_answer": "EPS was $4.10, up 14%.",
            **metadata,
        },
    }


def _requests(**metadata: Any) -> list[dict[str, Any]]:
    rows, _ = build_requests(
        [_rubric(**metadata)],
        {"q1": "EPS was $3.60."},
        {"q1": "EPS rose."},
        final_answer=FINAL_ANSWER,
        rubric_judge=RUBRIC_JUDGE,
        grader_runs=3,
    )
    return rows


def _message(text: str) -> dict[str, Any]:
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def _reply(text: str, *, incomplete: bool = False) -> dict[str, Any]:
    return {
        "output": [{"type": "reasoning", "summary": []}, _message(text)],
        "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
    }


def _write_rollouts(
    directory: Path, requests: list[dict[str, Any]], replies: list[Any], *, repeat: int = 0
) -> None:
    directory.mkdir(parents=True)
    with (directory / "rollouts_materialized_inputs.jsonl").open("w") as stream:
        for index, row in enumerate(requests):
            stream.write(json.dumps({**row, "_ng_task_index": index, "_ng_rollout_index": 0}))
            stream.write("\n")
    with (directory / "rollouts.jsonl").open("w") as stream:
        for index, response in enumerate(replies):
            reply = {"_ng_task_index": index, "_ng_rollout_index": repeat, "response": response}
            stream.write(json.dumps(reply) + "\n")


def _graded_reply(row: dict[str, Any], earns: dict[str, int], **missed: set[int]) -> dict[str, Any]:
    """A reply giving each candidate its reward in ``earns``, failing the criteria in ``missed``."""
    passes = earns[row["candidate"]] and row["check"] not in missed.get(row["candidate"], set())
    if row["kind"] == "final_answer":
        return _reply(f"Rating: [[{2 if earns[row['candidate']] else 0}]]")
    return _reply(
        json.dumps({"extracted_evidence": "...", "score": 1 if passes else 0, "reason": "..."})
    )


def test_every_criterion_becomes_a_weighted_check_gated_by_must_pass_or_all() -> None:
    assert rubric_checks(RUBRIC) == [
        {
            "operator": "correctness",
            "criteria": "States diluted EPS of $4.10 for fiscal 2022",
            "modifiers": {"severity": 3, "category": "must_pass"},
        },
        {
            "operator": "correctness",
            "criteria": "Notes the rise from €3.60",
            "modifiers": {"severity": 1},
        },
        {
            "operator": "correctness",
            "criteria": "Says EPS rose 14%",
            "modifiers": {"severity": 2, "category": "must_pass"},
        },
    ]
    assert [
        check["modifiers"].get("category") for check in rubric_checks(RUBRIC, criteria="all")
    ] == ["must_pass"] * 3
    with pytest.raises(ValueError, match="criteria"):
        rubric_checks(RUBRIC, criteria="some")


def test_the_finance_judge_prompts_load_with_their_placeholders() -> None:
    final_answer = judge_template(PROMPTS / "finance_sec_search_judge.yaml")
    for placeholder in ("{question}", "{expected_answer}", "{generated_answer}"):
        assert final_answer.count(placeholder) == 1
    rubric_judge = rubric_template(PROMPTS / "finance_sec_search_criterion_judge.yaml")
    for placeholder in ("{question}", "{generated_answer}", "{criterion}"):
        assert rubric_judge.count(placeholder) == 1
    assert '"score"' in rubric_judge


def test_each_answer_is_requested_in_both_reward_modes_as_the_environment_fills_them() -> None:
    rows, report = build_requests(
        [_rubric(teacher_answer="EPS was $4.10 [[2]].")],
        {"q1": "EPS was $3.60."},
        {},
        final_answer=FINAL_ANSWER,
        rubric_judge=RUBRIC_JUDGE,
        grader_runs=3,
    )

    teacher = [row for row in rows if row["candidate"] == "teacher"]
    assert [(row["kind"], row["check"], row["run"]) for row in teacher] == [
        ("final_answer", 0, 0),
        *[("correctness", check, run) for check in range(3) for run in range(3)],
    ]
    assert teacher[0]["responses_create_params"]["input"] == [
        {
            "role": "user",
            "content": f"Q: {PROMPT}\nREF: Diluted EPS was $4.10.\nA: EPS was $4.10 [2].",
        }
    ]
    assert teacher[1]["responses_create_params"]["input"] == [
        {
            "role": "user",
            "content": f"{PROMPT}|States diluted EPS of $4.10 for fiscal 2022|EPS was $4.10 [[2]].",
        },
    ]
    assert report == {
        "rubrics": 1,
        "criteria": 3,
        "must_pass_criteria": 2,
        "grader_runs": 3,
        "requests": 30,
        "missing": {"heldout_negative": 1},
    }


@pytest.mark.parametrize(
    ("text", "score"),
    [
        ('Reasoning first. {"extracted_evidence": "...", "score": 1, "reason": "ok"}', 1),
        ('```json\n{"score": 0, "reason": "no"}\n```', 0),
        ('{"score": "pass"}', None),
        ('{"score": true}', None),
        ("1, with no JSON", None),
        ("", None),
        ('It wrote {"score": 1}.\n{"score": 0, "reason": "no"}', 0),
        ('{"reason": "EBITDAR_{WMT} is $5.2B", "score": 1}', 1),
    ],
)
def test_a_rubric_mode_reply_is_read_as_the_environment_reads_it(
    text: str, score: int | None
) -> None:
    assert grader_result(text) == score


def test_the_rubric_judge_prompt_is_filled_as_the_environment_fills_it() -> None:
    assert rubric_messages("{question}|{criterion}|{generated_answer}", "Q", "C", "A") == [
        {"role": "user", "content": "Q|C|A"}
    ]


def test_a_criterion_passes_on_a_strict_majority_of_its_votes() -> None:
    assert (majority([1, 0, 0]), majority([1, 1, 0]), majority([1, 0]), majority([])) == (
        0,
        1,
        0,
        None,
    )


def test_votes_join_their_requests_and_an_unrated_final_answer_is_unresolved(
    tmp_path: Path,
) -> None:
    rows = _requests()
    replies = [_graded_reply(row, EARNS) for row in rows]
    reference_final = next(
        index for index, row in enumerate(rows) if row["candidate"] == "reference"
    )
    teacher_final = next(index for index, row in enumerate(rows) if row["candidate"] == "teacher")
    replies[reference_final] = _reply("Rating: [[2]]", incomplete=True)
    replies[teacher_final] = {"output": [_message("no verdict"), {"type": "reasoning"}]}
    _write_rollouts(tmp_path / "rollouts", rows, replies)

    votes = judge_votes(tmp_path / "rollouts")

    assert votes[("q1", "reference", "final_answer", 0)] == [None]
    assert votes[("q1", "teacher", "final_answer", 0)] == [None]
    assert votes[("q1", "build_negative", "final_answer", 0)] == [0]
    assert votes[("q1", "teacher", "correctness", 1)] == [1, 1, 1]
    assert votes[("q1", "heldout_negative", "correctness", 2)] == [0, 0, 0]


def test_votes_fail_when_the_replies_dont_match_the_requests_one_to_one(tmp_path: Path) -> None:
    rows = _requests()
    replies = [_graded_reply(row, EARNS) for row in rows]
    _write_rollouts(tmp_path / "short", rows, replies[:-1])
    _write_rollouts(tmp_path / "extra", rows[:-1], replies)
    _write_rollouts(tmp_path / "repeat", rows, replies, repeat=1)

    for name in ("short", "extra", "repeat"):
        with pytest.raises(ValueError, match="don't match its requests one to one"):
            judge_votes(tmp_path / name)


@pytest.mark.parametrize(
    ("rewards", "kept", "reasons"),
    [
        (EARNS, True, []),
        ({**EARNS, "reference": 0}, False, ["reference: reward 0"]),
        ({**EARNS, "heldout_negative": 1}, False, ["heldout_negative: reward 1"]),
        ({**EARNS, "build_negative": None}, False, ["build_negative: unresolved"]),
        ({**EARNS, "teacher": 0}, False, ["teacher: reward 0"]),
    ],
)
def test_a_rubric_is_kept_when_correct_answers_earn_the_rubric_reward_and_wrong_ones_do_not(
    rewards: dict[str, int | None], kept: bool, reasons: list[str]
) -> None:
    graded = {candidate: {"rubric_all": reward} for candidate, reward in rewards.items()}
    assert verdict(graded, reward="rubric_all") == (kept, reasons)


def test_decide_counts_must_pass_criteria_or_every_criterion(tmp_path: Path) -> None:
    rows = _requests()
    # The incomplete answer gets both must-pass criteria right but misses R2.
    earns = {**EARNS, "heldout_negative": 1}
    replies = [_graded_reply(row, earns, heldout_negative={1}) for row in rows]
    _write_rollouts(tmp_path / "rollouts", rows, replies)
    votes = judge_votes(tmp_path / "rollouts")

    must_pass = decide([_rubric()], votes, tmp_path / "must_pass")
    every = decide([_rubric()], votes, tmp_path / "all", rubric_checks_kind="all")

    assert (must_pass["kept"], every["kept"]) == (0, 1)
    assert (
        must_pass["keepable_by_rubric_checks"]
        == every["keepable_by_rubric_checks"]
        == {
            "must_pass": 0,
            "all": 1,
        }
    )
    assert every["rewards"]["heldout_negative"] == {
        "rubric_must_pass": {"1": 1},
        "rubric_all": {"0": 1},
        "final_answer": {"1": 1},
    }
    assert every["rubric_vs_final_answer"]["rubric_all"]["heldout_negative"] == {
        "final_answer_only": 1
    }
    assert every["kept_median_checks"] == 3
    [verdict_row] = [
        json.loads(line) for line in (tmp_path / "all/verdicts.jsonl").read_text().splitlines()
    ]
    assert verdict_row["checks"] == {"must_pass": 2, "all": 3}


def test_a_reference_missing_a_criterion_that_does_not_gate_keeps_the_rubric(
    tmp_path: Path,
) -> None:
    rows = _requests()
    # The reference answer misses R2, which doesn't gate the reward.
    replies = [_graded_reply(row, EARNS, reference={1}) for row in rows]
    _write_rollouts(tmp_path / "rollouts", rows, replies)

    report = decide([_rubric()], judge_votes(tmp_path / "rollouts"), tmp_path / "out")

    assert report["kept"] == 1
    assert report["rewards"]["reference"] == {
        "rubric_must_pass": {"1": 1},
        "rubric_all": {"0": 1},
        "final_answer": {"1": 1},
    }


def test_the_command_line_writes_requests_then_decides(tmp_path: Path) -> None:
    rubrics = tmp_path / "rubrics.jsonl"
    rubrics.write_text(json.dumps(_rubric()) + "\n")
    for name, answer in (("build.jsonl", "EPS was $3.60."), ("heldout.jsonl", "EPS rose.")):
        (tmp_path / name).write_text(json.dumps({"id": "q1", "rejected_answer": answer}) + "\n")
    requests_dir = tmp_path / "requests"

    main(
        [
            "requests",
            *("--rubrics", str(rubrics)),
            *("--build_negatives", str(tmp_path / "build.jsonl")),
            *("--heldout_negatives", str(tmp_path / "heldout.jsonl")),
            *("--final_answer_prompt", str(PROMPTS / "finance_sec_search_judge.yaml")),
            *("--rubric_judge_prompt", str(PROMPTS / "finance_sec_search_criterion_judge.yaml")),
            *("--grader_runs", "1"),
            *("--output_dir", str(requests_dir)),
        ]
    )
    rows = [json.loads(line) for line in (requests_dir / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == 4 * (1 + 3)
    assert all(
        PROMPT in "".join(message["content"] for message in row["responses_create_params"]["input"])
        for row in rows
    )
    _write_rollouts(tmp_path / "rollouts", rows, [_graded_reply(row, EARNS) for row in rows])
    main(
        [
            "decide",
            *("--rubrics", str(rubrics)),
            *("--rollouts", str(tmp_path / "rollouts")),
            *("--output_dir", str(tmp_path / "decide")),
            *("--rubric_checks", "all"),
        ]
    )

    report = json.loads((tmp_path / "decide/report.json").read_text())
    assert (report["kept"], report["rubric_checks"]) == (1, "all")


@pytest.mark.parametrize(
    ("stage", "config", "message"),
    [
        (RubricCheckRequestsStage(), {"rubrics": "/r", "output_dir": "/o"}, "build_negatives"),
        (
            RubricCheckRequestsStage(),
            {
                **dict.fromkeys(RubricCheckRequestsStage.PATHS, "/p"),
                "output_dir": "/o",
                "grader_runs": 0,
            },
            "grader_runs",
        ),
        (
            RubricDecisionStage(),
            {"rubrics": "/r", "rollouts": "/j", "output_dir": "/o", "surprise": 1},
            "surprise",
        ),
        (
            RubricDecisionStage(),
            {"rubrics": "/r", "rollouts": "/j", "output_dir": "/o", "rubric_checks": "some"},
            "rubric_checks",
        ),
    ],
)
def test_the_stages_reject_bad_options(stage: Any, config: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stage.validate_config(config)
