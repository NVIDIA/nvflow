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

"""Criteria mined from the student's graded answers: the mining request, the script checks, the caps, the merge and the
three stages end to end with every model faked."""

import copy
import json
from pathlib import Path

import pytest
from nvgdp_pdf.sdg import calls as sdg_calls
from nvgdp_pdf.sdg import client, layout, mining, pipeline, task_filter
from nvgdp_pdf.sdg import worker as sdg_worker
from nvgdp_pdf.sdg.storage import in_shard, rows, write_rows

PLAIN = pipeline.settings()
ID = "sdg-aaaaaaaaaaaaaaaa-none-01"
REQUEST = (
    "Which plans can I afford on $400 a month, and what does each one cost? "
    "Please also give me the enrollment deadline."
)
ANSWERS = [
    "Plan B costs $421 per month. The plan covers dental care for all employees. Plan A costs $300.",
    "Plan B costs $412 per month and Plan A costs $300, so only Plan A fits.",
    "Plan A is $300 and Plan B is $412. Enrollment closes on March 15.",
    "Only Plan A ($300) fits the budget. Plan B is $412. The deadline is March 15.",
]


def criterion(index, text, kind="explicit", page=1):
    return {
        "index": index,
        "criterion": text,
        "kind": kind,
        "evidence_pages": [page],
        "needs_visual": False,
        "authored_evidence_pages": [page],
        "authored_index": index,
    }


def rubric():
    return [
        criterion(1, "The response should correctly state the Plan A premium: $300."),
        criterion(2, "The response should correctly state the Plan B premium: $412.", page=2),
        criterion(
            3,
            "The response should avoid counting Plan B as affordable on a $400 budget.",
            "avoid",
            2,
        ),
    ]


def task(tmp_path, criteria=None, task_id=ID, pages=3):
    """A source-checked task on a prepared three-page document."""
    folder = tmp_path / "doc"
    if not folder.exists():
        folder.mkdir(parents=True)
        listed = []
        for page in range(1, pages + 1):
            (folder / f"page-{page:04d}.png").write_bytes(b"png")
            text = f"Text of page {page} " * 3
            listed.append({"page_number": page, "text": text, "image": f"page-{page:04d}.png"})
        (folder / "manifest.json").write_text(json.dumps({"pages": listed}))
    return {
        "document_id": "sha0",
        "responses_create_params": {
            "input": [{"role": "user", "content": [{"type": "input_text", "text": REQUEST}]}]
        },
        "verifier_metadata": {
            "task_id": task_id,
            "domain": "HR",
            "prompt": REQUEST,
            "criteria": criteria if criteria is not None else rubric(),
            "document_manifest": str(folder / "manifest.json"),
            "source_pdf": str(folder / "source.pdf"),
        },
        "source": {
            "recipe": "sdg",
            "pair_id": "pair0",
            "source_verified": True,
            "source_pages": pages,
            "source_review": "/somewhere/source-review.json",
            "dropped_criteria": [],
            "optional_criteria": [],
            "sdg": {
                "conditioned_on": "none",
                "validator": {"passed": True, "problems": [], "attempts": 1},
                "validator_after_verify": [],
            },
        },
    }


def grade(task_id, attempt, final, passed):
    checks = [
        {
            "index": n,
            "passed": ok,
            "reason": "because",
            "request_id": f"r{attempt}-{n}",
            "rollout_sha256": "x",
        }
        for n, ok in enumerate(passed, 1)
    ]
    row = {
        "task_id": task_id,
        "attempt_id": attempt,
        "rollout_sha256": "x",
        "status": "completed" if final else "incomplete",
        "final": final,
        "evaluations": checks if final else [],
        "num_criteria": len(passed),
    }
    if final:
        row.update(passed=list(passed), mean=sum(passed) / len(passed), strict=all(passed))
    return row


def grades(task_id=ID):
    """The four answers' grades on the rubric: the first answer fails criterion 2."""
    passed = [(True, False, True)] + [(True, True, True)] * 3
    return [
        grade(task_id, attempt, ANSWERS[attempt], verdicts)
        for attempt, verdicts in enumerate(passed)
    ]


def reply(**changes):
    """What the author model returns: four findings (two usable) and three criteria (two usable)."""
    found = {
        "findings": [
            {
                "n": 1,
                "type": "unsupported",
                "answers": [1, 2],
                "claim": "The plan covers dental care for all employees.",
                "why": "Page 2 limits dental cover to full-time staff.",
                "pages": [2],
            },
            {
                "n": 2,
                "type": "omission",
                "answers": [1, 2],
                "claim": "the enrollment deadline",
                "why": "Page 3 gives March 15 as the deadline.",
                "pages": [3],
            },
            {
                "n": 3,
                "type": "unsupported",
                "answers": [3],
                "claim": "Plan A costs $300.",
                "why": "no such answer",
                "pages": [1],
            },
            {
                "n": 4,
                "type": "unsupported",
                "answers": [2],
                "claim": "Plan C is free for veterans.",
                "why": "Not in the document.",
                "pages": [1],
            },
        ],
        "criteria": [
            {
                "finding": 1,
                "criterion": "The response should avoid stating that dental care is covered for all employees. "
                "In other words, it should limit dental cover to full-time staff.",
                "expected": "Dental cover is for full-time staff only.",
                "evidence_pages": [2],
                "needs_visual": False,
            },
            {
                "finding": 2,
                "criterion": "The response should correctly state the enrollment deadline: March 15.",
                "expected": "March 15",
                "evidence_pages": [3],
                "needs_visual": False,
            },
            {
                "finding": 4,
                "criterion": "The response should avoid stating that Plan C is free for veterans.",
                "expected": "There is no Plan C.",
                "evidence_pages": [1],
                "needs_visual": False,
            },
        ],
    }
    found.update(changes)
    return found


def read_answers():
    return mining.student_answers(grades(), 2)


def test_the_request_shows_the_task_the_graded_answers_and_the_room(
    tmp_path,
):
    text = mining.mine_prompt(task(tmp_path), read_answers(), 3, PLAIN)
    assert f"<request>\n{REQUEST}\n</request>" in text and "(3 pages)" in text
    assert "2. The response should correctly state the Plan B premium: $412. [explicit]" in text
    assert (
        "3. The response should avoid counting Plan B as affordable on a $400 budget. [avoid]"
        in text
    )
    assert f"<answer_1>\n{ANSWERS[0]}\n</answer_1>\nAnswer 1 failed criteria: 2." in text
    assert f"<answer_2>\n{ANSWERS[1]}\n</answer_2>\nAnswer 2 failed no criterion." in text
    assert ANSWERS[2] not in text  # two answers are read; the others are held out
    # three avoid slots by this step's cap, but the validator allows four avoid criteria and the rubric has one
    assert (
        "at most 3 criteria on unsupported findings and at most 4 criteria on omissions, at most 4 in all"
        in text
    )
    assert not any("{" + name + "}" in text for name in mining.PLACEHOLDERS)


def test_only_fully_graded_answers_with_text_are_read_lowest_attempt_first():
    found = grades()
    found[1]["status"] = "grading_incomplete"  # the judge did not finish answer 1
    found.append(grade("t", 4, "", (True, True, True)))  # no final text
    found.append(grade("t", 5, "x" * 150, (False, False, False)))
    answers = mining.student_answers(reversed(found), None, 120)
    assert [(a["number"], a["attempt_id"]) for a in answers] == [
        (1, 0),
        (2, 2),
        (3, 3),
    ]  # the 150-character answer is too long
    assert answers[0]["failed"] == [2] and answers[1]["failed"] == []
    assert [a["attempt_id"] for a in mining.student_answers(found, 2)] == [0, 2]


def test_findings_and_criteria_are_checked_by_script(tmp_path):
    parsed = mining.parse_reply(reply(), task(tmp_path), read_answers(), 3, PLAIN)
    first, second = parsed["findings"]
    # Finding 1 names answers 1 and 2, but only answer 1 says it: the script keeps the answer that holds the claim.
    assert (first["type"], first["answers"], first["attempts"], first["pages"]) == (
        "unsupported",
        [1],
        [0],
        [2],
    )
    assert (second["type"], second["answers"], second["attempts"]) == ("omission", [1, 2], [0, 1])
    assert [r["problem"] for r in parsed["rejected_findings"]] == [
        "answers must be numbers of the answers shown",
        "the claim is not in the answers it names",
    ]
    avoid, state = parsed["criteria"]
    assert (avoid["index"], avoid["kind"], avoid["evidence_pages"], avoid["needs_visual"]) == (
        1,
        "avoid",
        [2],
        False,
    )
    assert (state["index"], state["kind"]) == (2, "explicit") and "skill" not in state
    assert list(avoid)[:5] == [
        "index",
        "criterion",
        "kind",
        "evidence_pages",
        "needs_visual",
    ]  # a rubric row
    assert avoid["mined"] == {
        "from": "student_answers",
        "finding": "unsupported",
        "answers": [0],
        "claim": "The plan covers dental care for all employees.",
        "why": "Page 2 limits dental cover to full-time staff.",
        "pages": [2],
        "expected": "Dental cover is for full-time staff only.",
        "candidate": 1,
    }
    assert state["mined"]["answers"] == [0, 1] and state["mined"]["finding"] == "omission"
    assert [(r["finding"], r["problems"], r["fixable"]) for r in parsed["rejected_criteria"]] == [
        (4, ["rests on no accepted finding"], False)
    ]
    for broken in (
        {"type": "style"},
        {"why": " "},
        {"claim": None},
        {"pages": [4]},
        {"pages": []},
        {"answers": []},
    ):
        bad = reply()
        bad["findings"][0].update(broken)
        assert (
            mining.parse_reply(bad, task(tmp_path), read_answers(), 3, PLAIN)["findings"][0]["n"]
            == 2
        )
    with pytest.raises(ValueError):
        mining.parse_reply([reply()], task(tmp_path), read_answers(), 3, PLAIN)


def test_wording_rules_are_the_validator_s_and_the_kind_follows_the_finding(tmp_path):
    def rejected(position, **changes):
        bad = reply()
        bad["criteria"][position].update(changes)
        return mining.parse_reply(bad, task(tmp_path), read_answers(), 3, PLAIN)[
            "rejected_criteria"
        ][0]

    semicolon = rejected(
        0,
        criterion="The response should avoid stating that dental care covers everyone; it does not.",
    )
    assert semicolon["problems"] == ["semicolon"] and semicolon["fixable"]
    assert rejected(
        0, criterion="The response should state that dental care is for full-time staff."
    )["problems"] == ['a criterion on an unsupported finding starts "The response should avoid"']
    assert rejected(1, criterion="The response should avoid leaving out the March 15 deadline.")[
        "problems"
    ] == ['a criterion on an omission does not start "The response should avoid"']
    assert rejected(1, evidence_pages=[9])["problems"] == [
        "evidence page beyond the document's 3 pages"
    ]
    # A criterion that says again what the rubric already checks is dropped, and so is a second one on a finding.
    repeat = rejected(
        1, criterion="The response should correctly state the premium of Plan B: $412."
    )
    assert (
        repeat["problems"][0].startswith(
            "repeats a criterion: The response should correctly state the Plan B"
        )
        and not repeat["fixable"]
    )
    twice = reply()
    twice["criteria"][2] = {
        **twice["criteria"][1],
        "criterion": "The response should mention the March 15 cut-off date.",
    }
    assert mining.parse_reply(twice, task(tmp_path), read_answers(), 3, PLAIN)["rejected_criteria"][
        0
    ]["problems"] == ["a second criterion on one finding"]


def test_caps_follow_the_settings_and_never_exceed_the_validator_s_limits(tmp_path):
    def room(criteria, **mine):
        return mining.slots(task(tmp_path, criteria), pipeline.settings({"mine": mine}))

    assert room(rubric()) == {"avoid": 3, "explicit": 4, "total": 4}
    assert room(rubric(), max_added=2) == {"avoid": 2, "explicit": 2, "total": 2}
    many = [criterion(n, f"The response should state fact {n}.") for n in range(1, 20)]
    assert room(many) == {
        "avoid": 1,
        "explicit": 1,
        "total": 1,
    }  # 19 of the validator's 20 are taken
    assert room(many + [criterion(20, "The response should state fact 20.")])["total"] == 0
    traps = [
        criterion(n, f"The response should avoid claiming thing {n}.", "avoid") for n in range(1, 5)
    ]
    assert room(traps) == {
        "avoid": 0,
        "explicit": 4,
        "total": 4,
    }  # four avoid criteria is the validator's limit
    with pytest.raises(ValueError):
        mining.limits({"mine": {"max_aded": 2}})
    # One slot: the first usable criterion takes it, the next is over the cap (and is not sent back for rewording).
    parsed = mining.parse_reply(reply(), task(tmp_path, many), read_answers(), 3, PLAIN)
    assert [c["kind"] for c in parsed["criteria"]] == ["avoid"]
    assert [(r["finding"], r["problems"], r["fixable"]) for r in parsed["rejected_criteria"]][
        0
    ] == (2, ["over the cap"], False)
    # No avoid slot: the omission is still taken, and the writer is told not to write avoid criteria.
    parsed = mining.parse_reply(reply(), task(tmp_path, traps), read_answers(), 3, PLAIN)
    assert [c["kind"] for c in parsed["criteria"]] == ["explicit"]
    assert "no room for another avoid criterion" in mining.mine_prompt(
        task(tmp_path, traps), read_answers(), 3, PLAIN
    )


def checked_criteria(tmp_path):
    """The new criteria as the source check returns them: its page numbers, the candidate's index kept."""
    found = mining.parse_reply(reply(), task(tmp_path), read_answers(), 3, PLAIN)["criteria"]
    return [
        {**c, "authored_evidence_pages": c["evidence_pages"], "authored_index": c["index"]}
        for c in found
    ]


def new_grades(verdicts):
    return [grade(ID, attempt, ANSWERS[attempt], passed) for attempt, passed in enumerate(verdicts)]


def test_merge_appends_and_leaves_the_request_and_the_old_criteria_untouched(tmp_path):
    before, old_grades = task(tmp_path), grades()
    frozen, frozen_grades = copy.deepcopy(before), copy.deepcopy(old_grades)
    # the judge on the two new criteria: answer 0 made the dental claim, answers 0 and 1 left the deadline out.
    extended, merged, outcome = mining.extend(
        before,
        checked_criteria(tmp_path),
        old_grades,
        new_grades([(False, False), (True, False), (True, True), (True, True)]),
        PLAIN,
    )
    assert before == frozen and old_grades == frozen_grades  # the inputs are not edited in place
    meta = extended["verifier_metadata"]
    assert (
        meta["prompt"] == REQUEST
        and extended["responses_create_params"] == frozen["responses_create_params"]
    )
    assert meta["criteria"][:3] == frozen["verifier_metadata"]["criteria"] and mining.untouched(
        frozen, extended
    )
    assert [c["index"] for c in meta["criteria"]] == [1, 2, 3, 4, 5]
    added = meta["criteria"][3:]
    assert [c["kind"] for c in added] == ["avoid", "explicit"] and all(
        "authored_index" not in c for c in added
    )
    assert [c["mined"]["from"] for c in added] == ["student_answers"] * 2
    assert [c["mined"]["answers"] for c in added] == [
        [0],
        [0, 1],
    ]  # the attempts each was written from
    assert all("mined" not in c for c in meta["criteria"][:3])
    assert extended["source"]["sdg"]["mined"] == {
        "from": "student_answers",
        "added": 2,
        "checked": 2,
        "criteria_before": 3,
        "dropped": [],
    }
    assert (
        task_filter.collect([extended], settings=PLAIN)[0]["validator_problems"] == []
    )  # still passes `sized`
    # The answers' grades on the extended rubric: the old verdicts first, then the new ones.
    assert [g["num_criteria"] for g in merged] == [5] * 4
    assert merged[0]["passed"] == [True, False, True, False, False] and merged[0]["mean"] == 0.4
    assert [e["index"] for e in merged[1]["evaluations"]] == [1, 2, 3, 4, 5] and merged[1][
        "evaluations"
    ][4]["mined"]
    assert merged[1]["evaluations"][:3] == frozen_grades[1]["evaluations"]
    assert merged[2]["strict"] and not merged[1]["strict"]
    assert [task_filter.reward(g) for g in merged] == [0.4, 0.8, 1.0, 1.0]
    assert outcome["added"][0]["failed_by"] == ["0"] and outcome["added"][1]["passed_by"] == [
        "2",
        "3",
    ]
    # A changed request or old criterion is caught.
    changed = copy.deepcopy(extended)
    changed["verifier_metadata"]["criteria"][0]["criterion"] += " "
    assert not mining.untouched(frozen, changed)


def test_a_criterion_needs_a_failing_source_answer_and_a_complete_grade(tmp_path):
    criteria = checked_criteria(tmp_path)
    # the judge passes answer 0 on the dental criterion although it was written from answer 0: dropped. The deadline
    # criterion fails on all four answers: kept, and counted.
    extended, merged, outcome = mining.extend(
        task(tmp_path),
        criteria,
        grades(),
        new_grades([(True, False), (False, False), (True, False), (True, False)]),
        PLAIN,
    )
    assert [c["mined"]["finding"] for c in extended["verifier_metadata"]["criteria"][3:]] == [
        "omission"
    ]
    assert outcome["dropped"] == [
        {
            "candidate": 1,
            "kind": "avoid",
            "finding": "unsupported",
            "reason": "the judge passed the answers it was written from",
        }
    ]
    assert outcome["added"][0]["index"] == 4 and outcome["added"][0]["passed_by"] == []
    assert merged[3]["passed"] == [True, True, True, False]
    off = pipeline.settings({"mine": {"require_judge_fail": False}})
    kept, _, _ = mining.extend(
        task(tmp_path), criteria, grades(), new_grades([(True, False)] * 4), off
    )
    assert len(kept["verifier_metadata"]["criteria"]) == 5
    # One answer's new grade is missing or unfinished: the task and its grades stay exactly as they were.
    original, old = task(tmp_path), grades()
    for partial in (
        new_grades([(False, False), (True, False), (True, True)]),
        [
            *new_grades([(False, False), (True, False), (True, True)]),
            {
                **grade(ID, 3, ANSWERS[3], (True,)),
                "status": "grading_incomplete",
            },
        ],
    ):
        same, same_grades, outcome = mining.extend(original, criteria, old, partial, PLAIN)
        assert same is original and same_grades is old
        assert (
            outcome["unchanged"] == "the new criteria were not graded on every answer"
            and not outcome["added"]
        )
    # An answer without final text counts as reward 0 on the longer rubric as before.
    with_empty = grades()[:3] + [grade(ID, 3, "", (True, True, True))]
    _, merged, _ = mining.extend(
        task(tmp_path),
        criteria,
        with_empty,
        new_grades([(False, False), (True, False), (True, True)]),
        PLAIN,
    )
    assert (
        merged[3]["status"] == "incomplete"
        and merged[3]["num_criteria"] == 5
        and task_filter.reward(merged[3]) == 0.0
    )
    # At merge the validator's limits hold too: a rubric already at four avoid criteria takes the omission only.
    full = rubric() + [
        criterion(n, f"The response should avoid claiming thing {n}.", "avoid") for n in (4, 5, 6)
    ]
    wide = [grade(ID, n, ANSWERS[n], (True,) * 6) for n in range(4)]
    extended, _, outcome = mining.extend(
        task(tmp_path, full), criteria, wide, new_grades([(False, False)] * 4), PLAIN
    )
    assert [c["kind"] for c in extended["verifier_metadata"]["criteria"][6:]] == ["explicit"]
    assert (
        outcome["dropped"][0]["reason"] == "the rubric limits"
        and "5 avoid criteria" in outcome["dropped"][0]["problems"][0]
    )


def stage(tmp_path, monkeypatch, replies, answers_of_second=1):
    """A run folder's inputs on disk and a fake model: the author model returns `replies` in turn, the checker
    supports every criterion it is shown. The second task has one graded answer unless told otherwise."""
    first, second = task(tmp_path), task(tmp_path, task_id="sdg-bbbbbbbbbbbbbbbb-none-02")
    unverified = task(tmp_path, task_id="sdg-cccccccccccccccc-none-03")
    unverified["source"]["source_verified"] = False
    root = tmp_path / "run"
    write_rows(root / "verify/tasks.jsonl", [first, second])
    write_rows(root / "verify/all-tasks.jsonl", [first, second, unverified])
    answered = grades() + grades("sdg-bbbbbbbbbbbbbbbb-none-02")[:answers_of_second]
    write_rows(root / "grade/grading/grades.jsonl", answered)

    def rollout(row, text):
        message = {"type": "message", "content": [{"type": "output_text", "text": text}]}
        return {**row, "response": {"status": "completed", "output": [message]}}

    write_rows(
        root / "profile/rollouts.jsonl",
        [
            rollout({**t, "_ng_rollout_index": g["attempt_id"]}, g["final"])
            for t in (first, second)
            for g in answered
            if g["task_id"] == t["verifier_metadata"]["task_id"]
        ],
    )
    document = {
        "sha256": "sha0",
        "domain": "HR",
        "pdf": "x.pdf",
        "pages": 3,
        "document_manifest": first["verifier_metadata"]["document_manifest"],
    }
    write_rows(root / "pairs.jsonl", [{"pair_id": "pair0", "document": document}])
    calls, queue = [], list(replies)

    def fake(config, output, filename, text, value, images=(), model="checker"):
        calls.append(
            {
                "model": model,
                "text": text,
                "images": [Path(p).name for p in images],
                "value": value,
                "output": str(output),
            }
        )
        if model == "author":
            return queue.pop(0)
        numbers = [
            int(line.split(".")[0])
            for line in text.split("Some of its grading criteria:\n")[1]
            .split("\n\n")[0]
            .splitlines()
        ]
        return {
            "criteria": [{"n": n, "verdict": "correct", "evidence_pages": [2]} for n in numbers],
            "realistic": True,
            "trick": False,
        }

    monkeypatch.setattr(sdg_calls, "rendered_call", fake)
    config = {
        "conditioned_on": "none",
        "settings": PLAIN,
        "concurrency": 1,
        "tasks": str(root / "verify/tasks.jsonl"),
        "grades": str(root / "grade/grading/grades.jsonl"),
        "output_dir": str(root / "mine"),
    }
    return root, config, calls


def test_mine_asks_once_per_task_sends_broken_wording_back_and_resumes(tmp_path, monkeypatch):
    broken = reply()
    broken["criteria"][1]["criterion"] = (
        "The response should correctly state the enrollment deadline; it is March 15."
    )
    root, config, calls = stage(tmp_path, monkeypatch, [broken, reply()])
    summary = mining.mine(config)
    assert len(calls) == 2 and all(
        call["model"] == "author" for call in calls
    )  # the author's writer, not the checker
    assert (
        calls[0]["images"] == ["0001.png", "0002.png", "0003.png"]
        and "Page 2\nText of page 2" in calls[0]["value"]["document_text"]
    )
    assert (
        calls[1]["text"].startswith(calls[0]["text"])
        and "- criterion on finding 2: semicolon" in calls[1]["text"]
    )
    assert calls[0]["output"].endswith(f"units/{ID}/mine-1")
    assert (
        summary["tasks_read"] == 2 and summary["tasks_asked"] == 1 and summary["passes"] == {2: 1}
    )
    assert summary["tasks_skipped"] == {"too few graded answers": 1}  # one answer: nothing is asked
    assert (
        summary["findings"] == {"unsupported": 1, "omission": 1}
        and summary["criteria_to_check"] == 2
    )
    assert summary["criteria_written"] == 3 and summary["criteria_dropped_by_script"] == {
        "rests on no accepted finding": 1
    }
    assert summary["findings_rejected"] == {
        "answers must be numbers of the answers shown": 1,
        "the claim is not in the answers it names": 1,
    }
    records = rows(root / "mine/mined.jsonl")
    assert [r["task_id"][4:8] for r in records] == ["aaaa", "bbbb"] and records[0][
        "answers_read"
    ] == [0, 1]
    unchecked = mining.report(records, [], {ID})  # the source check failed on the task
    assert (unchecked["criteria_dropped_by_check"], unchecked["criteria_not_checked"]) == (0, 2)
    (candidate,) = rows(root / "mine/candidates.jsonl")
    # The row the source check reads: the same request, only the new criteria, and not verified yet.
    assert (
        candidate["verifier_metadata"]["prompt"] == REQUEST
        and candidate["source"]["source_verified"] is False
    )
    assert [c["index"] for c in candidate["verifier_metadata"]["criteria"]] == [1, 2]
    assert "source_review" not in candidate["source"] and candidate["source"]["pair_id"] == "pair0"
    # A second run asks nothing: every task has its saved record.
    again = mining.mine(config)
    assert len(calls) == 2 and {k: v for k, v in again.items() if k != "seconds"} == {
        k: v for k, v in summary.items() if k != "seconds"
    }
    # A folder made with other settings is refused, never mixed.
    with pytest.raises(ValueError, match="mined with another mine"):
        mining.mine(
            {
                **config,
                "settings": pipeline.settings({"mine": {"max_added": 1}}),
            }
        )
    # A task whose saved record is gone is asked again; the others are not.
    (root / f"mine/units/{ID}/mined.json").unlink()
    again = mining.mine(config)  # the fake has no reply left: that one call fails
    assert len(calls) == 3 and [error["task_id"] for error in again["errors"]] == [ID]


def test_a_failed_rewording_pass_keeps_the_first_pass(tmp_path, monkeypatch):
    broken = reply()
    broken["criteria"][1]["criterion"] = (
        "The response should correctly state the enrollment deadline; it is March 15."
    )
    root, config, calls = stage(tmp_path, monkeypatch, [broken, ["not", "an", "object"]])
    summary = mining.mine(config)
    record = rows(root / "mine/mined.jsonl")[0]
    assert (
        len(calls) == 2
        and summary["errors"] == []
        and record["passes"] == 1
        and "findings" in record["retry_error"]
    )
    assert [c["kind"] for c in record["criteria"]] == ["avoid"] and record["rejected_criteria"][0][
        "problems"
    ] == ["semicolon"]
    # A first pass that cannot be read is the task's error: it gets no record and its rubric stays as it is.
    other = tmp_path / "other"
    root, config, calls = stage(other, monkeypatch, [{"criteria": []}])
    summary = mining.mine(config)
    assert [e["task_id"][4:8] for e in summary["errors"]] == ["aaaa"] and summary["tasks_read"] == 1
    assert rows(root / "mine/candidates.jsonl") == []


def judging(graded):
    """The grade operation, faked: an answer fails a new criterion when the criterion was written from it.
    Every graded answer is added to `graded`."""

    def judge(config):
        found = []
        for row in rows(config["rollouts"]):
            checks = row["verifier_metadata"]["criteria"]
            graded.append(
                (
                    row["verifier_metadata"]["task_id"],
                    row["_ng_rollout_index"],
                    [c["criterion"] for c in checks],
                )
            )
            found.append(
                grade(
                    row["verifier_metadata"]["task_id"],
                    row["_ng_rollout_index"],
                    "answer",
                    [row["_ng_rollout_index"] not in c["mined"]["answers"] for c in checks],
                )
            )
        write_rows(Path(config["output_dir"]) / "grading/grades.jsonl", found)
        return {"answers": len(found)}

    return judge


def inline_rollout(row: dict) -> dict:
    verdict = grades()[row["_ng_rollout_index"]]
    return {
        **row,
        "criterion_evaluations": [
            {
                "index": c["index"],
                "criterion": c["criterion"],
                "passed": passed,
                "score": str(int(passed)),
                "rationale": "because",
                "response": {"id": f"judge-{c['index']}"},
            }
            for c, passed in zip(
                row["verifier_metadata"]["criteria"], verdict["passed"], strict=True
            )
        ],
    }


def test_inline_import_keeps_missing_grades_distinct_from_failures(tmp_path, monkeypatch) -> None:
    root, _, _ = stage(tmp_path, monkeypatch, [])
    run = {"run_dir": str(root), "profile_judge": "local"}
    config = layout.stage_config("grade", run)
    batch = [inline_rollout(row) for row in rows(root / "profile/rollouts.jsonl")[:4]]
    batch[0]["mask_sample"] = True
    batch[1]["criterion_evaluations"].pop()
    batch[2]["response"]["status"] = "incomplete"
    for check in batch[3]["criterion_evaluations"]:
        check.update(passed=False, score="0")
    write_rows(config["rollouts"], batch)
    summary = sdg_worker.grade(config)
    assert summary["statuses"] == {"grading_incomplete": 2, "incomplete": 1, "completed": 1}
    saved = rows(root / "grade/grading/grades.jsonl")
    assert [task_filter.reward(g) for g in saved] == [None, None, 0.0, 0.0]
    assert saved[3]["strict"] is False and saved[3]["evaluations"][0]["reason"] == "because"
    assert sdg_worker.run_stage(config)["reused"]
    with pytest.raises(ValueError, match="judge changed"):
        sdg_worker.run_stage({**config, "profile_judge": "other"})
    write_rows(config["rollouts"], [batch[0]])
    with pytest.raises(RuntimeError, match="Systemic judge errors"):
        sdg_worker.grade(config)
    write_rows(config["rollouts"], [batch[3], batch[3]])
    with pytest.raises(ValueError, match="Duplicate"):
        sdg_worker.grade(config)
    write_rows(config["rollouts"], [{**batch[3], "verification_skipped": True}])
    with pytest.raises(ValueError, match="inline verdicts"):
        sdg_worker.grade(config)
    write_rows(config["rollouts"], [])
    assert sdg_worker.grade(config)["answers"] == 0


@pytest.mark.parametrize("inline", [False, True])
def test_the_mine_stages_extend_the_rubric_the_filter_reads(tmp_path, monkeypatch, inline) -> None:
    """Two mine shards, mine_verify, mine_grade and the filter, each on the config layout.stage_config
    gives it for one run folder."""
    third = reply()
    # Now a finding the script accepts, whose criterion the checker will not support.
    third["findings"][3].update(answers=[1], claim="Plan A costs $300.")
    root, _, calls = stage(tmp_path, monkeypatch, [third])
    answers = root / "profile" / layout.ROLLOUTS  # where the collection stage leaves the answers
    answers.parent.mkdir(parents=True)
    (root / "profile/rollouts.jsonl").rename(answers)
    run = {"rubric_extension": True, "run_dir": str(root)}
    if inline:
        run["profile_judge"] = "/weights/judge"
        write_rows(answers, [inline_rollout(row) for row in rows(answers)])
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        report = sdg_worker.grade(layout.stage_config("grade", run))
        assert report["grading"]["criterion_calls"] == 0
        assert report["statuses"] == {"completed": 5}
        simple = layout.stage_config("filter", {"run_dir": str(root)})
        original = sdg_worker.select({**simple, "output_dir": str(root / "simple-filter")})
        assert original["kept_tasks"] == 1
        decision = next(d for d in rows(root / "simple-filter/decisions.jsonl") if d["kept"])
        assert decision["student_rewards"] == [2 / 3, 1.0, 1.0, 1.0]
    # Without rubric extension the filter reads the source check's tasks and the first grades.
    before = layout.stage_config("filter", {"run_dir": str(root)})
    assert before["tasks"] == str(root / "verify/all-tasks.jsonl")
    assert before["student"] == str(root / "grade/grading/grades.jsonl")
    # With it the filter waits for mine_grade: a job that is running, or one that failed, has written
    # files and no completion file.
    (root / "mine_grade").mkdir()
    (root / "mine_grade/all-tasks.jsonl").write_text("")
    with pytest.raises(ValueError, match="the mine stages have not finished"):
        sdg_worker.select(layout.stage_config("filter", run))
    assert not (root / "filter").exists()

    # A task's shard follows its id: each shard reads its own tasks and no other.
    ids = [task["verifier_metadata"]["task_id"] for task in rows(root / "verify/tasks.jsonl")]
    for index in range(2):
        mined = mining.mine({**layout.stage_config("mine", run, index, 2), "concurrency": 1})
        share = [i for i in ids if in_shard(i, [index, 2])]
        assert mined["tasks_read"] == len(share)
        assert [r["task_id"] for r in rows(root / f"mine/shard-{index}/mined.jsonl")] == share
        assert (root / f"mine/shard-{index}/completion.json").exists()
    assert len(calls) == 1  # the task with one graded answer is not asked about
    # A shard with no task has nothing to do, calls no model and still finishes.
    empty = next(i for i in range(16) if not any(in_shard(task, [i, 16]) for task in ids))
    idle = {**layout.stage_config("mine", run, empty, 16), "output_dir": str(tmp_path / "idle")}
    assert mining.mine(idle)["tasks_read"] == 0 and len(calls) == 1
    assert (tmp_path / "idle/completion.json").exists()

    def checks(config, output, filename, text, value, images=(), model="checker"):
        # only the new criteria are checked
        assert model == "checker" and "Plan C is free" in text and "Plan B premium" not in text
        return {
            "criteria": [
                {"n": 1, "verdict": "correct", "evidence_pages": [2]},
                {"n": 2, "verdict": "correct", "evidence_pages": [3]},
                {"n": 3, "verdict": "unsupported", "reason": "page 1 does not mention Plan C"},
            ],
            "realistic": True,
            "trick": False,
        }

    monkeypatch.setattr(sdg_calls, "rendered_call", checks)
    # mine_verify is the verify operation on every shard's candidates: a candidate holds one to four criteria.
    checking = layout.stage_config("mine_verify", run)
    verified = sdg_worker.OPERATIONS[checking["operation"]](checking)
    assert verified["verified"] == 1 and verified["criteria_dropped"] == 1
    (kept,) = rows(root / "mine_verify/tasks.jsonl")
    assert [c["mined"]["candidate"] for c in kept["verifier_metadata"]["criteria"]] == [1, 2]
    assert kept["verifier_metadata"]["criteria"][1]["evidence_pages"] == [3]  # the checker's pages

    graded = []
    if inline:
        monkeypatch.setenv("SLURM_MASTER_NODE", "test-node")

        def post(self, payload, request_id):
            assert self.runtime["api_base"] == "http://test-node:5000/v1"
            assert payload["model"] == run["profile_judge"]
            prompt = payload["messages"][0]["content"]
            attempt = next(i for i, text in enumerate(ANSWERS) if text in prompt)
            criterion = next(
                c for c in kept["verifier_metadata"]["criteria"] if c["criterion"] in prompt
            )
            graded.append((attempt, criterion["index"]))
            passed = attempt not in criterion["mined"]["answers"]
            content = json.dumps({"score": str(int(passed)), "rationale": "because"})
            return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}, 0.1

        monkeypatch.setattr(client.ModelClient, "post", post)
    else:
        monkeypatch.setattr(
            sdg_worker, "grading_summary", lambda config: (judging(graded)(config), None)
        )
    grading = layout.stage_config("mine_grade", run)
    report = mining.mine_grade(grading)
    # The four saved answers of the mined task are graded on the two supported new criteria only.
    if inline:
        assert sorted(graded) == [(n, i) for n in range(4) for i in (1, 2)]
    else:
        assert [(task_id[4:8], attempt, len(texts)) for task_id, attempt, texts in graded] == [
            ("aaaa", n, 2) for n in range(4)
        ]
    assert report["checked_tasks_without_record"] == 0
    assert (
        report["tasks_read"] == 2
        and report["criteria_to_check"] == 3
        and report["criteria_dropped_by_check"] == 1
    )
    assert report["criteria_added"] == 2
    assert report["criteria_added_by_kind"] == {"avoid": 1, "explicit": 1}
    assert report["tasks_extended"] == 1 and report["criteria_dropped_by_judge"] == 0
    assert report["tasks_unchanged_why"] == {"too few graded answers": 1}
    assert report["student_pass_rate_on_added"] == {
        "answers_read": {"verdicts": 4, "pass_rate": 0.25},
        "answers_held_out": {"verdicts": 4, "pass_rate": 1.0},
    }
    assert json.loads((root / "mine_grade/mine-report.json").read_text())["criteria_added"] == 2
    extended = rows(root / "mine_grade/all-tasks.jsonl")
    assert [len(task["verifier_metadata"]["criteria"]) for task in extended] == [5, 3, 3]
    assert [
        task["verifier_metadata"]["task_id"][4:8] for task in rows(root / "mine_grade/tasks.jsonl")
    ] == ["aaaa", "bbbb"]
    assert len(rows(root / "mine_grade/grades.jsonl")) == 5  # four answers and the other task's one

    # The mine stages are finished, so the same filter config now names their files: the same tasks with
    # the mined criteria appended, and the grades on the longer rubrics.
    config = layout.stage_config("filter", run)
    assert config["tasks"] == str(root / "mine_grade/all-tasks.jsonl")
    assert config["student"] == str(root / "mine_grade/grades.jsonl")
    assert config.pop("needs") == str(root / "mine_grade/completion.json")
    assert {**config, "tasks": before["tasks"], "student": before["student"]} == before
    # On the old rubric three of the four answers pass everything; on the extended one the task is still
    # kept, and its rewards are the new ones.
    selected = sdg_worker.select(config)
    assert selected["kept_tasks"] == 1 and selected["authored_tasks"] == 3
    assert selected["pool"] == config["tasks"]
    decision = next(d for d in rows(root / "filter/decisions.jsonl") if d["kept"])
    assert decision["criteria"] == 5 and decision["student_rewards"] == [0.4, 0.8, 1.0, 1.0]
    (chosen,) = rows(root / "filter/selected-tasks.jsonl")
    assert chosen["verifier_metadata"]["prompt"] == REQUEST
    assert chosen["source"]["sdg"]["mined"]["added"] == 2
    # A second run grades nothing new and writes the same files (the grader's input does not change).
    saved = (root / "mine_grade/rollouts.jsonl").read_text()
    mining.mine_grade(grading)
    assert (root / "mine_grade/rollouts.jsonl").read_text() == saved
    if inline:
        assert len(graded) == 8
    # A stage before this one that left nothing fails this one: no task passes through as it was.
    with pytest.raises(RuntimeError, match="Missing inputs: .'checked'"):
        mining.mine_grade({**grading, "checked": str(root / "none")})
    assert not (root / "mine_grade/completion.json").exists()


def test_a_probe_judge_that_is_down_fails_the_score_and_is_asked_again(tmp_path, monkeypatch):
    document = {"sha256": "sha0", "domain": "HR", "pdf": "x", "pages": 3}
    manifest = task(tmp_path)["verifier_metadata"]["document_manifest"]
    write_rows(tmp_path / "documents.jsonl", [{**document, "document_manifest": manifest}])
    sweep = {"skill": "read_table", "question": "List.", "parts": [{}] * 3}
    up = []

    def refused():  # a call that got no answer, as calls.call marks it
        error = ConnectionError()
        error.no_answer = True
        raise error

    def fake(config, output, filename, *rest):
        if filename == "sweeps.yaml":  # a sweep whose pages are no list is dropped
            return {"questions": [{**sweep, "pages": [2]}, sweep]}
        return {"parts": [], "result": "", "extra_wrong_items": 0} if up else refused()

    monkeypatch.setattr(sdg_calls, "rendered_call", fake)
    run = {"conditioning": {"skills": True, "failures": True}, "run_dir": str(tmp_path)}
    run["student_model"] = "/checkpoints/student"
    run["documents"] = str(tmp_path / "documents.jsonl")

    def step(name):
        return sdg_worker.OPERATIONS[name](layout.stage_config(name, run))

    assert step("sweeps")["sweeps"] == 1 and step("confirm")
    message = {"type": "message", "content": [{"text": "an answer"}]}
    answer = {"verifier_metadata": {"task_id": "probe-sha0-1"}, "response": {"output": [message]}}
    answers = [{**answer, "_ng_rollout_index": k} for k in range(4)]
    write_rows(tmp_path / "probe" / layout.ROLLOUTS, answers)
    with pytest.raises(RuntimeError, match="Systemic judge errors"):
        step("score")
    assert not list(tmp_path.rglob("hard.json"))
    up.append(1)  # the judge is back: the four error verdicts are not final
    assert step("score")["judge_errors"] == 0 and list(tmp_path.rglob("hard.json"))


def test_a_failed_teacher_call_is_sent_again_on_the_rerun(tmp_path, monkeypatch):
    from nvgdp_pdf.sdg.teacher import AdaptiveTeacher

    asked = []
    monkeypatch.setattr(AdaptiveTeacher, "generate", lambda *call: asked.append(call[2]) or 1 / 0)
    write_rows(tmp_path / "verify/tasks.jsonl", [task(tmp_path)])
    config = layout.stage_config("teacher", {"run_dir": str(tmp_path)})
    for _ in range(2):  # the second run replays the request the first one lost
        with pytest.raises(RuntimeError, match="Systemic teacher errors"):
            sdg_worker.teacher(config)
    assert asked == [0, 0] and not (tmp_path / "teacher/completion.json").exists()
