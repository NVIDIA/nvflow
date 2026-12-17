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

"""Task generation: the conditioning slot, the rubric validator, the task-criteria filter and the stage glue."""

import json
import re
from pathlib import Path

import pytest
import yaml
from nvgdp_pdf.sdg import calls as sdg_calls
from nvgdp_pdf.sdg import costs, layout, pipeline, task_filter
from nvgdp_pdf.sdg import inputs as sdg_inputs
from nvgdp_pdf.sdg import validator as sdg_validator
from nvgdp_pdf.sdg import worker as sdg_worker
from nvgdp_pdf.sdg.client import ModelClient
from nvgdp_pdf.sdg.storage import in_shard, rows, write_rows

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = pipeline.settings()


def cards():
    profiles = [
        {
            "id": f"p{i}",
            "domain": "HR",
            "document_type": "policy",
            "role": f"Benefits analyst {i}",
        }
        for i in range(4)
    ]
    styles = [{"id": "s1", "domain": "HR", "voice": "Brief and direct."}]
    catalog = [
        {
            "id": "c1",
            "name": "Wrong row",
            "description": "Takes the neighbouring row.",
            "weight": 7,
        },
        {"id": "c2", "name": "Missed exception", "description": "Ignores a footnote.", "weight": 3},
    ]
    return profiles, styles, catalog


def documents(tmp_path, count=2, pages=3):
    """Prepared documents in the HR domain: a manifest and page images each, and no PDF."""
    out = []
    for n in range(count):
        folder = tmp_path / f"doc{n}"
        folder.mkdir(parents=True)
        listed = []
        for page in range(1, pages + 1):
            (folder / f"page-{page:04d}.png").write_bytes(b"png")
            text = f"Text of page {page} " * 3
            listed.append({"page_number": page, "text": text, "image": f"page-{page:04d}.png"})
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({"text_extraction": "test OCR", "pages": listed}))
        out.append(
            {
                "sha256": f"sha{n}",
                "domain": "HR",
                "document_type": "policy",
                "pdf": str(folder / "source.pdf"),
                "document_manifest": str(manifest),
                "pages": pages,
            }
        )
    return out


def missed(item, right, wrong, said=()):
    """One part the student missed in `wrong` of four tries, as the score stage lists it."""
    return {
        "item": item,
        "right": right,
        "said": list(said),
        "wrong_tries": wrong,
        "tries": 4,
        "left_out": 0 if said else wrong,
    }


# One document's hard spots as the score stage lists them: a sweep with the parts the student missed.
SPOTS = {
    "sha0": [
        {
            "skill": "read_table",
            "question": "List every plan with its monthly premium.",
            "pages": [2],
            "needs_image": True,
            "parts": [
                missed("Plan B premium", "$412", 2, ["$421"]),
                missed("Plan C premium", "$388", 4),
            ],
        }
    ]
}


OFF = {"skills": False, "failures": False}
SKILLS = {"skills": True, "failures": False}
FAILURES = {"skills": False, "failures": True}
BOTH = {"skills": True, "failures": True}


def plain_pairs(tmp_path):
    """Pairs with both conditioning switches off."""
    profiles, styles, _ = cards()
    return sdg_inputs.assign(documents(tmp_path / "plain"), profiles, styles, OFF, SETTINGS)


def assign_config(tmp_path, conditioning, docs, run_dir=None):
    """The assign stage's config for a run under tmp_path, with this file's cards in place of the repo's."""
    write_rows(tmp_path / "documents.jsonl", docs)
    for name, value in zip(layout.CARDS, cards(), strict=True):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    run = {
        "conditioning": conditioning,
        "run_dir": str(run_dir or tmp_path / "run"),
        "documents": str(tmp_path / "documents.jsonl"),
    }
    own = {name: str(tmp_path / f"{name}.json") for name in layout.CARDS}
    return {**layout.stage_config("assign", run), **own}


def fake_calls(monkeypatch, reply):
    """Answer every model call with `reply(call)`; returns the list the calls are recorded in."""
    seen = []

    def fake(config, output, filename, text, value, images=(), model="checker"):
        names = [Path(p).name for p in images]
        seen.append(
            {"file": filename, "model": model, "text": text, "value": value, "images": names}
        )
        return reply({**seen[-1], "config": config})

    monkeypatch.setattr(sdg_calls, "rendered_call", fake)
    return seen


def checked(count, flagged=()):
    """The checker's reply on `count` criteria: all supported by page 2, apart from the flagged ones."""
    verdicts = [
        {"n": n, "verdict": "unsupported" if n in flagged else "correct", "evidence_pages": [2]}
        for n in range(1, count + 1)
    ]
    return {"criteria": verdicts, "realistic": True, "trick": False}


def good_task():
    def criterion(text, kind, pages, visual=False):
        return {"criterion": text, "kind": kind, "evidence_pages": pages, "needs_visual": visual}

    return {
        "request": "What do I owe?",
        "criteria": [
            criterion(
                "The response should correctly state the 2023 premium: $412.", "explicit", [2]
            ),
            criterion(
                "The response should correctly calculate the annual cost: $4,944 (acceptable range: 4,940 to 4,950).",
                "explicit",
                [2, 3],
            ),
            criterion(
                "The response should mention that the rate applies only after the waiting period.",
                "implicit",
                [1],
            ),
            criterion(
                "The response should avoid counting the anchor bolt allowance as a premium.",
                "avoid",
                [3],
                True,
            ),
        ],
    }


def test_validator_passes_a_sized_rubric_and_names_each_broken_rule():
    assert sdg_validator.validate_task(good_task(), {"max_page_count": 3}) == []
    assert sdg_validator.shape(good_task()) == {
        "criteria": 4,
        "checked_numbers": 3,
        "explicit": 2,
        "implicit": 1,
        "avoid": 1,
    }

    def problems(change, limits=None):
        task = good_task()
        change(task["criteria"])
        return " | ".join(
            sdg_validator.validate_task(task, {"max_page_count": 3, **(limits or {})})
        )

    assert "opener" in problems(lambda c: c[0].update(criterion="States the premium."))
    assert "semicolon" in problems(
        lambda c: c[0].update(criterion=c[0]["criterion"] + "; and the date")
    )
    assert "banned verb" in problems(
        lambda c: c[0].update(criterion="The response should correctly reconcile the totals.")
    )
    assert "kind mismatch" in problems(lambda c: c[3].update(kind="explicit"))
    assert "kind must be" in problems(lambda c: c[0].update(kind="Primary Intent"))
    assert "evidence_pages" in problems(lambda c: c[0].update(evidence_pages=["p. 4"]))
    assert "beyond the document" in problems(lambda c: c[0].update(evidence_pages=[9]))
    assert "needs_visual" in problems(lambda c: c[0].pop("needs_visual"))
    assert "2 criteria" in problems(lambda c: c.__delitem__(slice(2, 4)))
    assert "5 criteria" in problems(lambda c: c.append(dict(c[0])), {"max_criteria": 4})
    assert "avoid criteria" in problems(lambda c: c.extend(dict(c[3]) for _ in range(4)))
    many = (
        "The response should correctly state the values: "
        + ", ".join(str(n) for n in range(100, 165))
        + "."
    )
    assert "checks 66 numbers" in problems(lambda c: c[0].update(criterion=many))
    assert sdg_validator.validate_tasks(
        [good_task(), {"request": "", "criteria": []}], {"max_page_count": 3}
    ).keys() == {2}
    # A rubric far from its planned size is a problem; one near it is not.
    plan = [{"criteria": 5}]
    assert sdg_validator.validate_tasks([good_task()], {"max_page_count": 3}, plan) == {}
    long = {**good_task(), "criteria": [good_task()["criteria"][0]] * 12}
    assert "the plan asks for about 5" in " ".join(
        sdg_validator.validate_tasks([long], {"max_page_count": 3}, plan)[1]
    )


def record(
    task_id,
    document="d1",
    verified=True,
    problems=(),
    teacher=(1.0,),
    student=(1.0, 0.5, 0.75, 1.0),
):
    return {
        "task_id": task_id,
        "document_id": document,
        "conditioned_on": "none",
        "criteria": 8,
        "verified": verified,
        "validator_problems": list(problems),
        "teacher_scores": None if teacher is None else list(teacher),
        "student_rewards": None if student is None else list(student),
    }


def test_filter_applies_each_criterion_and_reports_the_yield():
    records = [
        record("keep"),
        record("unverified", verified=False),
        record("oversized", problems=["20 criteria"]),
        record("teacher-fails", teacher=(0.9, 0.5, 0.75)),
        record("teacher-fourth-try", teacher=(0.5, 0.5, 0.5, 1.0)),
        record("always-solved", student=(1.0, 1.0, 1.0, 1.0)),
        record("no-spread", student=(0.5, 0.5, 0.5, 0.5)),
        record("too-few-answers", student=(1.0, 0.5, None, 0.75)),
        record("no-teacher", teacher=None),
    ]
    # By default (RL tasks) the teacher does not have to pass.
    by_default = {d["task_id"]: d["failed"] for d in task_filter.select(records, SETTINGS)[0]}
    assert (
        by_default["teacher-fails"]
        == by_default["teacher-fourth-try"]
        == by_default["no-teacher"]
        == []
    )
    # With the teacher criterion switched on (SFT data), all five decide.
    five = pipeline.settings({"criteria": {"enabled": list(task_filter.CRITERIA)}})
    decisions, selected, report = task_filter.select(records, five)
    failed = {d["task_id"]: d["failed"] for d in decisions}
    assert failed["keep"] == [] and selected == ["keep"]
    assert failed["unverified"] == ["verified"] and failed["oversized"] == ["sized"]
    assert (
        failed["teacher-fails"]
        == failed["teacher-fourth-try"]
        == failed["no-teacher"]
        == ["teacher_solves"]
    )
    assert failed["always-solved"] == ["student_not_always", "student_varies"]
    assert failed["no-spread"] == ["student_varies"]
    assert failed["too-few-answers"] == ["student_not_always", "student_varies"]
    assert report["kept_tasks"] == 1 and report["authored_tasks"] == 9 and report["short_by"] == 999
    assert report["authored_per_1000_kept"] == 9000.0
    assert [step["remaining"] for step in report["funnel"]] == [8, 7, 4, 2, 1]
    assert report["alone"]["student_varies"] == {"pass": 6, "fail": 2, "no_evidence": 1}

    # Thresholds are settings, not code: a lower teacher bar and a standard-deviation spread change the verdicts.
    loose = pipeline.settings(
        {
            "teacher": {"minimum_score": 0.8, "max_attempts": 3},
            "criteria": {
                "enabled": list(task_filter.CRITERIA),
                "reward_spread": {"measure": "sd", "minimum": 0.3},
            },
        }
    )
    verdicts = {d["task_id"]: d["verdicts"] for d in task_filter.select(records, loose)[0]}
    assert (
        verdicts["teacher-fails"]["teacher_solves"] is True
        and verdicts["keep"]["student_varies"] is False
    )


def test_criteria_off_keeps_every_task_and_the_draw_is_seeded():
    records = [
        record(f"t{n:02d}", document=f"d{n % 3}", verified=n % 2 == 0, student=None, teacher=None)
        for n in range(12)
    ]

    def drawn(found, **selection):
        chosen = pipeline.settings({"criteria": {"enabled": []}, "selection": selection})
        return task_filter.select(found, chosen)

    decisions, selected, report = drawn(records, count=5, seed=7)
    assert all(d["kept"] for d in decisions) and len(selected) == 5 and report["funnel"] == []
    assert selected == drawn(list(reversed(records)), count=5, seed=7)[1]
    assert selected != drawn(records, count=5, seed=8)[1]
    assert len(drawn(records, count=12, max_tasks_per_document=1)[1]) == 3
    with pytest.raises(ValueError):
        task_filter.select(records, pipeline.settings({"criteria": {"enabled": ["hardest"]}}))


def test_collect_reads_saved_teacher_and_student_results():
    task = {
        "document_id": "d1",
        "verifier_metadata": {
            "task_id": "t1",
            "prompt": "What do I owe?",
            "criteria": [{"index": i, **c} for i, c in enumerate(good_task()["criteria"], 1)],
        },
        "source": {
            "source_verified": True,
            "source_pages": 3,
            "sdg": {"conditioned_on": "skills-failures"},
        },
    }

    def grade(attempt, status, checks=()):
        return {
            "task_id": "t1",
            "attempt_id": attempt,
            "status": status,
            "num_criteria": 4,
            "evaluations": list(checks),
        }

    grades = [
        grade(1, "completed", [{"index": i, "passed": i != 2} for i in range(1, 5)]),
        grade(0, "incomplete"),
        grade(2, "grading_incomplete"),
    ]
    teacher = [
        {"task_id": "t1", "attempts": [{"attempt": 1, "score": 1.0}, {"attempt": 0, "score": 0.75}]}
    ]
    found = task_filter.collect([task], teacher, grades, SETTINGS)[0]
    assert (
        found["conditioned_on"] == "skills-failures"
        and found["verified"]
        and found["validator_problems"] == []
    )
    assert found["teacher_scores"] == [0.75, 1.0] and found["student_rewards"] == [0.0, 0.75, None]


def test_filter_can_use_only_graded_answers_for_selection_and_curriculum():
    from nvgdp_pdf.rl_tasks import easy_first

    tasks = [
        {
            "document_id": name,
            "verifier_metadata": {"task_id": name, "prompt": "Report the total.", "criteria": []},
            "source": {},
        }
        for name in ("perfect", "mixed", "few")
    ]
    grades = []
    for name, scores in {
        "perfect": [2, 2, None, None],
        "mixed": [2, 1, 1, 1],
        "few": [0, None, None, None],
    }.items():
        for attempt, score in enumerate(scores):
            grades.append(
                {
                    "task_id": name,
                    "attempt_id": attempt,
                    "status": "completed" if score is not None else "incomplete",
                    "num_criteria": 2,
                    "evaluations": [{"passed": i < score} for i in range(2)]
                    if score is not None
                    else [],
                }
            )
    settings = pipeline.settings(
        {"criteria": {"enabled": ["student_varies", "student_not_always"]}}
    )

    def decide():
        return task_filter.select(task_filter.collect(tasks, (), grades, settings), settings)

    original, selected, _ = decide()
    assert set(selected) == {"perfect", "mixed"}
    assert easy_first(tasks, original)[0]["document_id"] == "mixed"
    settings["student"]["min_graded_answers"] = 2
    decisions, selected, _ = decide()
    assert selected == ["mixed"]
    by_id = {d["task_id"]: d for d in decisions}
    assert by_id["perfect"]["student_rewards"] == [1.0, 1.0, None, None]
    assert by_id["few"]["student_rewards"] == [0.0, None, None, None]
    assert by_id["few"]["verdicts"]["student_not_always"] is None
    assert easy_first(tasks, decisions)[0]["document_id"] == "perfect"
    for invalid in (0, True, 5):
        settings["student"]["min_graded_answers"] = invalid
        with pytest.raises(ValueError, match="min_graded_answers"):
            decide()


def test_documents_are_read_from_the_manifest_only(tmp_path):
    docs = documents(tmp_path, count=1)
    report = sdg_inputs.check_document(docs[0])
    assert (
        report["text_extraction"] == "test OCR"
        and report["pages"] == 3
        and report["empty_text_pages"] == []
    )
    pages, text, images = sdg_inputs.document_inputs(docs[0], tmp_path / "view")
    assert text.startswith("Page 1\nText of page 1")
    assert [p.name for p in images] == ["0001.png", "0002.png", "0003.png"]
    assert images[1].resolve() == (tmp_path / "doc0/page-0002.png").resolve()
    # No source PDF exists in this test: nothing in these stages opens it.
    assert not Path(docs[0]["pdf"]).exists()


def test_hard_spots_show_the_most_useful_sweeps_and_parts_within_the_limits(tmp_path):
    def sweep(question, *parts):
        return {"skill": "compute", "question": question, "parts": list(parts)}

    spots = [
        sweep("always", missed("a1", "x", 4), missed("a2", "x", 4), missed("a3", "x", 4)),
        sweep(
            "mixed", missed("m-always", "x", 4), missed("m-once", "x", 1), missed("m-twice", "x", 2)
        ),
        sweep("one", missed("o", "x", 1)),
    ]
    said = sweep(
        "q",
        missed("left-out-3", "x", 3),
        missed("wrong-1", "x", 1, ["y"]),
        missed("always-left-out", "x", 4),
        missed("always-wrong", "x", 4, ["z"]),
    )
    listed = [
        {"sha256": "a", "spots": spots},
        {"sha256": "b", "spots": []},
        {"sha256": "c", "spots": [said]},
    ]
    write_rows(tmp_path / "hard-spots.jsonl", listed)
    shown = sdg_inputs.load_hard_spots([tmp_path / "hard-spots.jsonl"], max_sweeps=2, max_parts=2)
    # Sweeps with parts missed only sometimes come first; inside a sweep those parts, the most often missed first.
    assert list(shown) == ["a", "c"] and [s["question"] for s in shown["a"]] == ["mixed", "one"]
    assert [p["item"] for p in shown["a"][0]["parts"]] == ["m-twice", "m-once"]

    # Wrong values first: inside "sometimes" and inside "always", parts with a stated wrong value come
    # before parts the student only left out. Off (the default) nothing changes.
    def order(**options):
        found = sdg_inputs.load_hard_spots([tmp_path / "hard-spots.jsonl"], **options)
        return [p["item"] for p in found["c"][0]["parts"]]

    assert order() == ["left-out-3", "wrong-1", "always-left-out", "always-wrong"]
    assert order(wrong_value_first=True) == [
        "wrong-1",
        "left-out-3",
        "always-wrong",
        "always-left-out",
    ]


def rollout(task_id, attempt, answer):
    return {
        "verifier_metadata": {"task_id": task_id},
        "_ng_rollout_index": attempt,
        "response": {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
        },
    }


def test_probe_writes_sweeps_confirms_parts_scores_the_student_and_reuses_its_cache(
    tmp_path, monkeypatch
):
    docs = documents(tmp_path)
    write_rows(tmp_path / "documents.jsonl", docs)
    parts = [
        {"item": f"Plan {name}", "value": value}
        for name, value in (("A", "$300"), ("B", "$412"), ("C", "$388"))
    ]
    listing = {
        "skill": "read_table",
        "question": "List every plan with its premium.",
        "parts": parts,
        "result": None,
        "pages": [2],
        "needs_image": True,
    }
    written = [
        listing,
        {"skill": "format", "question": "Use a table.", "parts": parts},  # no sweep can test it
        {"skill": "compute", "question": "Add two premiums.", "parts": parts[:2]},  # too few parts
        {"skill": "compute", "question": "Add up all the premiums.", "parts": parts, "pages": [2]},
    ]

    def reply(call):
        if call["file"] == "sweeps.yaml":
            return {"questions": written}
        if call["file"] == "reread.yaml":
            first = {"n": 1, "answer": "A $300, B $412, C $399"}
            return {"answers": [first, {"n": 2, "answer": ""}]}
        sampling = call["config"]["sampling"]["judge_parts"]
        assert (
            call["model"] == "judge_parts" and sampling["response_format"]["type"] == "json_schema"
        )
        answer = call["text"].split("READER'S ANSWER\n")[1]
        # The teacher's second reading disagrees with itself on plan C; a student answer names its own verdicts.
        verdicts = (
            ["correct", "correct", "wrong"] if answer.startswith("A $300") else answer.split()
        )
        return {
            "parts": [
                {"n": n, "verdict": v, "student_says": "$421" if v == "wrong" else ""}
                for n, v in enumerate(verdicts, 1)
            ],
            "result": "not_applicable",
            "extra_wrong_items": 0,
        }

    calls = fake_calls(monkeypatch, reply)
    # First with the second reading on; the default, without it, is checked at the end.
    config = {
        "settings": pipeline.settings({"probe": {"second_reading": True}}),
        "runtimes": SETTINGS["models"]["runtimes"],
        "sampling": SETTINGS["models"]["sampling"],
        "probe_dir": str(tmp_path / "probe"),
        "documents": str(tmp_path / "documents.jsonl"),
        "student_model": "/checkpoints/student-a",
        "concurrency": 2,
    }

    def run(operation, folder, **changes):
        folder = str(tmp_path / folder)
        return sdg_worker.OPERATIONS[operation]({**config, **changes, "output_dir": folder})

    done = run("sweeps", "sweeps")
    assert done["written"] == 2 and done["sweeps"] == 4 and done["errors"] == []
    first, second = (
        next(c for c in calls if c["file"] == name) for name in ("sweeps.yaml", "reread.yaml")
    )
    asked = first["text"]
    assert "(HR; policy; 3 pages)" in asked and "Write about 12 sweeps" in asked
    assert "  - read_table: Read a table or form." in asked and "  - format:" not in asked
    assert not re.search(r"\{[a-z_]+\}", asked) and len(first["images"]) == 3
    assert "1. List every plan with its premium.\n\n2. Add up all the premiums." in second["text"]

    confirmed = run("confirm", "confirm")
    assert (confirmed["confirmed_parts"], confirmed["parts"], confirmed["rows"]) == (4, 12, [2])
    student = tmp_path / "probe/students/student-a-k4"
    assert json.loads((tmp_path / "probe/documents/sha0/confirmed.json").read_text()) == {
        "1": [True, True, False],
        "2": [False] * 3,
    }
    # The stage's own folder holds every probe row in one file: what the probe collection answers.
    asked = rows(tmp_path / "confirm/rows.jsonl")
    assert asked == rows(student / "rows/tasks.jsonl")
    assert [r["verifier_metadata"]["task_id"] for r in asked] == ["probe-sha0-1", "probe-sha1-1"]
    meta = asked[0]["verifier_metadata"]
    assert asked[0]["document_id"] == "sha0"
    assert meta["document_manifest"] == docs[0]["document_manifest"]
    assert meta["prompt"].endswith("no explanation is needed.\n\nList every plan with its premium.")

    # The student: right, plan B wrong, no answer, plan A left out and plan B wrong. The third part is unconfirmed.
    answers = ["correct correct correct", "correct wrong correct", "", "missing wrong correct"]
    rollouts = [
        rollout(f"probe-{sha}-1", k, a) for sha in ("sha0", "sha1") for k, a in enumerate(answers)
    ]
    write_rows(tmp_path / "half.jsonl", rollouts[:4])
    with pytest.raises(RuntimeError, match="answers are missing"):
        run("score", "score", rollouts=str(tmp_path / "half.jsonl"))
    write_rows(tmp_path / "rollouts.jsonl", rollouts)
    answered = {"rollouts": str(tmp_path / "rollouts.jsonl")}
    scored = run("score", "score", **answered)
    assert (
        scored["confirmed_parts_scored"] == 4
        and scored["sometimes_wrong"] == 4
        and scored["unconfirmed_parts"] == 2
    )
    assert scored["missed_by_skill"] == {"read_table": "4/4"}
    assert scored["documents_with_hard_spots"] == 2
    spot = {key: listing[key] for key in ("skill", "question", "pages", "needs_image")}
    plan_a = {**missed("Plan A", "$300", 1), "tries": 3}
    plan_b = {**missed("Plan B", "$412", 2, ["$421"]), "tries": 3}
    assert json.loads((student / "documents/sha0/hard.json").read_text()) == [
        {**spot, "parts": [plan_a, plan_b]}
    ]

    # The hard spots reach the author through the assign stage, which reads the score stage's file.
    assert not list(tmp_path.rglob("pairs.jsonl"))
    assigned = sdg_worker.OPERATIONS["assign"](assign_config(tmp_path, BOTH, docs, tmp_path))
    assert (
        assigned["documents"] == 2
        and assigned["documents_with_slot_content"] == 2
        and assigned["documents_without_hard_spots"] == 0
    )
    assert (
        'Plan B: correct is $412; the assistant said "$421" (sometimes: wrong in 2 of 3 tries)'
        in pipeline.author_prompt(rows(tmp_path / "pairs.jsonl")[0])
    )

    # A second run on the same folder calls no model and probes nothing again.
    before = len(calls)
    assert run("sweeps", "again")["already_done"] == 2
    again = run("confirm", "again")
    assert (again["newly_confirmed"], again["rows"], again["documents_already_scored"]) == (
        0,
        [0],
        2,
    )
    assert rows(tmp_path / "again/rows.jsonl") == []  # nothing is left for the student to answer
    rescored = run("score", "again", **answered)
    assert (rescored["documents_scored_now"], rescored["documents_listed"]) == (0, 2)
    assert rows(tmp_path / "again/hard-spots.jsonl") == rows(tmp_path / "score/hard-spots.jsonl")
    # Another student reuses the sweeps and gets its own rows; changed probe settings are refused, not reused.
    other = run("confirm", "b", student_model="/checkpoints/student-b")
    assert other["rows"] == [2] and other["student"] == "student-b-k4" and len(calls) == before
    with pytest.raises(ValueError, match="made with another min_parts"):
        run("sweeps", "c", settings=pipeline.settings({"probe": {"min_parts": 4}}))
    # The same folder name, another checkpoint.
    with pytest.raises(ValueError, match="made with another student_model"):
        run("confirm", "d", student_model="/elsewhere/student-a")

    # The default: no second reading. The author model's parts are the reference, every part counts as
    # confirmed, and the confirm stage calls no model; it only writes the student's rows.
    plain = {"settings": SETTINGS, "probe_dir": str(tmp_path / "probe-plain")}
    assert run("sweeps", "e", **plain)["written"] == 2
    assert [c["file"] for c in calls[before:]] == ["sweeps.yaml", "sweeps.yaml"]
    unchecked = run("confirm", "e", **plain)
    assert unchecked["confirmed_parts"] == unchecked["parts"] == 12 and unchecked["rows"] == [4]
    assert len(calls) == before + 2
    # A cache made with the second reading is not reused without it.
    with pytest.raises(ValueError, match="second_reading"):
        run("sweeps", "f", settings=SETTINGS)


def test_author_retries_with_the_validator_findings_and_verify_keeps_supported_criteria(
    tmp_path, monkeypatch
):
    pair = plain_pairs(tmp_path)[0]
    pair["shape"] = [{"criteria": 4, "implicit": 1, "avoid": 1}] * 3  # the sample task's size
    write_rows(tmp_path / "pairs.jsonl", [pair])
    bad = good_task()
    bad["criteria"][0]["criterion"] += "; and the date"

    def reply(call):
        if call["model"] == "author":
            # The second pass returns the bare list of tasks, as the author model sometimes does.
            return {"tasks": [bad]} if len(calls) == 1 else [good_task()]
        return checked(4, flagged=[3])

    calls = fake_calls(monkeypatch, reply)
    config = {
        "conditioned_on": "none",
        "settings": SETTINGS,
        "inputs": str(tmp_path / "pairs.jsonl"),
        "output_dir": str(tmp_path / "author"),
        "concurrency": 1,
    }
    summary = sdg_worker.author(config)
    assert summary["tasks"] == 1 and summary["sized"] == 1 and summary["author_passes"] == {2: 1}
    # The first pass is the author prompt with the document's text and page images.
    assert calls[0]["text"] == pipeline.author_prompt(pair)
    assert calls[0]["images"] == ["0001.png", "0002.png", "0003.png"]
    assert "Page 2\nText of page 2" in calls[0]["value"]["document_text"]
    assert calls[1]["text"].startswith(calls[0]["text"])
    assert "task 1: 1: semicolon" in calls[1]["text"]
    (draft,) = rows(tmp_path / "author/drafts.jsonl")
    assert draft["verifier_metadata"]["task_id"].startswith("sdg-")
    assert draft["source"]["sdg"]["conditioned_on"] == "none"
    assert draft["source"]["sampled_modes"] == {"conditioned_on": "none"}

    verified = sdg_worker.verify(
        {
            **config,
            "output_dir": str(tmp_path / "verify"),
            "drafts": str(tmp_path / "author/drafts.jsonl"),
            "source_prompt": str(PROJECT / "prompts/sdg/source-check.yaml"),
        }
    )
    assert verified["verified"] == 1 and verified["criteria_dropped"] == 1
    (task,) = rows(tmp_path / "verify/tasks.jsonl")
    kinds = [c["kind"] for c in task["verifier_metadata"]["criteria"]]
    assert kinds == ["explicit", "explicit", "avoid"]
    assert task["source"]["sdg"]["validator_after_verify"] == []
    checks = calls[-1]
    assert checks["model"] == "checker" and "kind: implicit" in checks["text"]
    assert "{{" not in checks["text"]
    report = sdg_worker.select(
        {
            "settings": pipeline.settings({"criteria": {"enabled": ["verified", "sized"]}}),
            "output_dir": str(tmp_path / "filter"),
            "tasks": str(tmp_path / "verify/all-tasks.jsonl"),
        }
    )
    assert report["kept_tasks"] == 1 and report["enabled"] == ["verified", "sized"]


def test_the_simple_recipe_takes_the_draft_as_written_in_one_pass(tmp_path, monkeypatch):
    write_rows(tmp_path / "pairs.jsonl", plain_pairs(tmp_path)[:1])
    plain = {"criterion": "States the 2023 premium; and the date.", "evidence_pages": [2]}
    calls = fake_calls(monkeypatch, lambda call: {"tasks": [{"request": "?", "criteria": [plain]}]})
    simple = {
        **SETTINGS,
        "prompts": {**SETTINGS["prompts"], "author": "generate-simple.yaml"},
        "author": {**SETTINGS["author"], "script_checks": False},
    }
    config = {"conditioned_on": "none", "settings": simple, "inputs": str(tmp_path / "pairs.jsonl")}
    summary = sdg_worker.author(
        {**config, "output_dir": str(tmp_path / "author"), "concurrency": 1}
    )
    assert summary["sized"] == 0 and len(calls) == 1 and '"role"' not in calls[0]["text"]
    (draft,) = rows(tmp_path / "author/drafts.jsonl")
    assert draft["verifier_metadata"]["task_id"].startswith("sdg-simple-")
    assert draft["source"]["sdg"]["validator"]["passed"] is None
    (criterion,) = draft["verifier_metadata"]["criteria"]
    assert criterion["kind"] == "explicit" and criterion["needs_visual"] is False


def test_author_shards_split_the_pairs_and_verify_and_the_filter_read_every_shard(
    tmp_path, monkeypatch
):
    """Two author shards, the source check and the filter, each on the config the layout gives it."""
    pairs = plain_pairs(tmp_path)
    for pair in pairs:
        pair["shape"] = [{"criteria": 4, "implicit": 1, "avoid": 1}] * 3
    root = tmp_path / "run"
    write_rows(root / "pairs.jsonl", pairs)
    run = {
        "run_dir": str(root),
        "settings": {"criteria": {"enabled": ["verified", "sized"]}},
    }
    fake_calls(
        monkeypatch,
        lambda call: {"tasks": [good_task()]} if call["model"] == "author" else checked(4),
    )
    # A pair's shard follows its id, so every pair is in exactly one shard whatever its place in the file.
    ids = sorted(pair["pair_id"] for pair in pairs)
    shares = [[i for i in ids if in_shard(i, [index, 2])] for index in range(2)]
    assert sorted(shares[0] + shares[1]) == ids
    for index in range(2):
        config = layout.stage_config("author", run, index, 2)
        summary = sdg_worker.author({**config, "concurrency": 1})
        assert summary["pairs"] == summary["tasks"] == len(shares[index])
        assert summary["errors"] == []
        # Each shard wrote the tasks of its own share of the pairs, in its own folder.
        drafts = rows(root / f"author/shard-{index}/drafts.jsonl")
        assert sorted(task["source"]["pair_id"] for task in drafts) == shares[index]
    verified = sdg_worker.verify(layout.stage_config("verify", run))
    assert verified["drafts"] == 2 and verified["verified"] == 2 and verified["errors"] == []
    assert sorted(task["source"]["pair_id"] for task in rows(root / "verify/tasks.jsonl")) == ids
    # The filter reads the source check's file and prices the run: every stage folder's hosted calls.
    for folder, cost in (("author/shard-0", 0.25), ("author/shard-1", 0.5), ("verify", 0.125)):
        write_rows(root / folder / "api-cost.jsonl", [{"model": "m", "cost": cost}])
    config = layout.stage_config("filter", run)
    report = sdg_worker.select(config)
    assert report["kept_tasks"] == 2 and report["pool"] == str(root / "verify/all-tasks.jsonl")
    assert len(rows(root / "filter/selected-tasks.jsonl")) == 2
    cost = json.loads((root / "filter/cost.json").read_text())
    assert cost == costs.summarize(root, 2)
    assert {name: stage["cost_usd"] for name, stage in cost["stages"].items()} == {
        "author": 0.75,
        "verify": 0.125,
    }
    assert cost["total"]["calls"] == 3 and cost["cost_usd_per_kept_task"] == 0.4375
    assert json.loads((root / "filter/completion.json").read_text()) == {
        "tasks": 2,
        "selected": 2,
        "criteria": ["verified", "sized"],
    }
    # With nothing to read the filter stops, and says where it looked.
    (root / "verify/all-tasks.jsonl").write_text("")
    with pytest.raises(ValueError, match="No task rows match .*verify/all-tasks.jsonl"):
        sdg_worker.select(config)


def test_assign_checks_the_documents_and_writes_one_pair_per_document_with_cards(tmp_path):
    docs = documents(tmp_path, count=3)
    docs[2]["domain"] = "Unlisted"  # no profile or style card: the document gets no pair
    config = assign_config(tmp_path, OFF, docs)
    del config["catalog"], config["hard_spots"]  # with both switches off it reads neither
    summary = sdg_worker.assign(config)
    assert summary == {
        "conditioned_on": "none",
        "documents": 2,
        "documents_without_cards": 1,
        "documents_with_slot_content": 0,
        "document_check": {
            "documents": 3,
            "pages": 9,
            "text_extraction": {"test OCR": 3},
            "pages_without_text": 0,
            "documents_without_any_text": 0,
        },
    }
    root = tmp_path / "run"
    assert json.loads((root / "assign/completion.json").read_text()) == summary
    checked = rows(root / "assign/documents-checked.jsonl")
    assert [row["sha256"] for row in checked] == ["sha0", "sha1", "sha2"]
    pairs = rows(root / "pairs.jsonl")
    assert [pair["document"]["sha256"] for pair in pairs] == ["sha0", "sha1"]
    assert all(pair["conditioning"] == {} and pair["conditioned_on"] == "none" for pair in pairs)
    # Every task has a planned request length, within the limits of configs/sdg.yaml.
    plan = SETTINGS["assign"]["request_words"]
    assert all(
        len(pair["request_words"]) == 3
        and all(plan["min"] <= words <= plan["max"] for words in pair["request_words"])
        for pair in pairs
    )
    # The draw depends on the documents, the cards and the seed alone: drawn again, it is the same.
    profiles, styles, _ = cards()
    again = sdg_inputs.assign(list(reversed(docs)), profiles, styles, OFF, SETTINGS)
    assert pairs == json.loads(json.dumps(again))
    # A document that cannot be read stops the stage before any pair is written.
    broken = documents(tmp_path / "broken", count=1)
    Path(broken[0]["document_manifest"]).write_text(json.dumps({"pages": []}))
    with pytest.raises(ValueError, match="numbered 1..N"):
        sdg_worker.assign(assign_config(tmp_path / "broken", OFF, broken))
    assert not (tmp_path / "broken/run/pairs.jsonl").exists()
    # No document with cards: the stage fails, leaves no completion file, and failure.json says why.
    for document in docs:
        document["domain"] = "Unlisted"
    with pytest.raises(RuntimeError, match="No document got a pair"):
        sdg_worker.assign(assign_config(tmp_path, OFF, docs))
    left = json.loads((root / "assign/failure.json").read_text())
    assert left["documents"] == 0 and left["documents_without_cards"] == 3
    assert not (root / "assign/completion.json").exists()


def test_assign_with_failure_conditioning_reads_the_hard_spots_the_score_stage_listed(tmp_path):
    docs = documents(tmp_path)
    config = assign_config(tmp_path, BOTH, docs)
    with pytest.raises(ValueError, match="hard spots are missing"):  # the score stage has not run
        sdg_worker.assign(config)
    spots = Path(config["hard_spots"])
    assert spots == tmp_path / "run/score/hard-spots.jsonl"
    write_rows(spots, [{"sha256": "sha0", "spots": SPOTS["sha0"]}, {"sha256": "sha1", "spots": []}])
    summary = sdg_worker.assign(config)
    # The document where the student missed nothing gets no task.
    assert (summary["documents"], summary["documents_without_hard_spots"]) == (1, 1)
    assert summary["documents_with_slot_content"] == 1 and summary["documents_without_cards"] == 0
    (pair,) = rows(config["pairs"])
    assert pair["document"]["sha256"] == "sha0" and pair["conditioned_on"] == "skills-failures"
    assert pair["conditioning"]["failures"] == SPOTS["sha0"]
    assert "Plan B premium: correct is $412" in pipeline.author_prompt(pair)
    # The student missed nothing anywhere: no pair, and the stage fails rather than hand on an empty file.
    write_rows(spots, [{"sha256": "sha0", "spots": []}])
    with pytest.raises(RuntimeError, match="No document got a pair"):
        sdg_worker.assign(config)
    left = json.loads((tmp_path / "run/assign/failure.json").read_text())
    assert left["documents"] == 0 and left["documents_without_hard_spots"] == 2


def test_stage_configs_carry_the_run_s_settings_and_follow_its_switches():
    run = {
        "run_dir": "/r/run/",
        "documents": "/r/documents.jsonl",
        "student_model": "/checkpoints/student",
    }
    # A stage's config differs between conditionings only in the switches and their name.
    failure = {**run, "conditioning": BOTH}
    author = layout.stage_config("author", run, 2, 8)
    assert (author["conditioning"], author["conditioned_on"]) == (OFF, "none")
    other = layout.stage_config("author", failure, 2, 8)
    assert (other["conditioning"], other["conditioned_on"]) == (BOTH, "skills-failures")
    assert {**other, "conditioning": OFF, "conditioned_on": "none"} == author
    names = [pipeline.conditioned_on(found) for found in (OFF, SKILLS, FAILURES, BOTH, {}, None)]
    assert names == ["none", "skills", "failures", "skills-failures", "none", "none"]
    # The run's `settings` change a threshold by its name.
    changed = {"teacher": {"max_attempts": 2, "minimum_score": 0.8}, "criteria": {"enabled": []}}
    teacher = layout.stage_config("teacher", {**run, "settings": changed})
    assert (teacher["max_attempts"], teacher["minimum_score"]) == (2, 0.8)
    filtering = layout.stage_config("filter", {**run, "settings": changed})
    assert filtering["settings"] == pipeline.settings(changed)
    # The probe operations share one folder, the run's own unless it names another, and only a run with
    # failure conditioning has them.
    assert layout.stage_config("sweeps", failure)["probe_dir"] == "/r/run/probe-cache"
    shared = {**failure, "probe_dir": "/shared/probe", "author_model": "/checkpoints/author"}
    for operation in layout.PROBE:
        found = layout.stage_config(operation, shared)
        assert found["probe_dir"] == "/shared/probe"
        assert found["author_model"] == "/checkpoints/author"
        for off in (run, {**run, "conditioning": SKILLS}):
            with pytest.raises(ValueError, match="probed only with failure conditioning"):
                layout.stage_config(operation, off)
    # The mine operations belong to rubric extension, and with it the filter reads their output.
    extended = {**run, "rubric_extension": True}
    for operation in layout.MINING:
        assert layout.stage_config(operation, extended)["output_dir"].startswith("/r/run/mine")
        with pytest.raises(ValueError, match="only with rubric extension"):
            layout.stage_config(operation, run)
    assert "needs" not in filtering and filtering["tasks"] == "/r/run/verify/all-tasks.jsonl"
    reading = layout.stage_config("filter", extended)
    assert reading["tasks"] == "/r/run/mine_grade/all-tasks.jsonl"
    assert reading["needs"] == "/r/run/mine_grade/completion.json"
    # The student's answers are collected by a workflow stage, not by an operation of the worker.
    with pytest.raises(ValueError, match="Unknown operation: probe"):
        layout.stage_config("probe", failure)
    # A run with a key the layout does not know, without its folder, or with a switch that is not a
    # switch is refused.
    with pytest.raises(ValueError, match=r"unknown keys: \['tag'\]"):
        layout.stage_config("author", {**run, "tag": 1})
    with pytest.raises(ValueError, match="run needs run_dir"):
        layout.stage_config("author", {**run, "run_dir": ""})
    for broken in ({"skills": "yes"}, {"topics": True}):
        with pytest.raises(ValueError, match="conditioning takes skills and failures"):
            layout.stage_config("author", {**run, "conditioning": broken})
    with pytest.raises(ValueError, match="rubric_extension is true or false"):
        layout.stage_config("author", {**run, "rubric_extension": "on"})


def test_source_check_drops_a_flagged_criterion_and_never_uses_the_checker_s_sentence(
    tmp_path,
):
    criteria = [
        {
            "index": n,
            "criterion": f"The response should state fact {n}.",
            "kind": "explicit",
            "evidence_pages": [1],
            "needs_visual": False,
        }
        for n in range(1, 6)
    ]
    task = {"verifier_metadata": {"criteria": criteria}, "source": {}}
    review = checked(5)
    # The checker flags criterion 4 and offers a sentence of its own.
    fixed = {"criterion": "The response should state the corrected fact 4.", "gold": "page 1"}
    review["criteria"][3].update(verdict="incorrect", fixed=fixed)
    # A saved review is reused for the request and criteria it was made for.
    review["checked_content_sha256"] = sdg_worker.checked_content(task)
    (tmp_path / "source-review.json").write_text(json.dumps(review))
    kept = sdg_worker.source_check({"settings": SETTINGS}, task, {"pages": 3}, tmp_path)

    # The flagged criterion goes and the author's text stays, although the checker offered a sentence.
    assert [c["criterion"] for c in kept["verifier_metadata"]["criteria"]] == [
        c["criterion"] for c in criteria if c["index"] != 4
    ]
    assert [d["verdict"] for d in kept["source"]["dropped_criteria"]] == ["incorrect"]
    assert "corrected fact" not in json.dumps(kept)


def test_the_conditioning_switches_change_only_the_slot_of_the_prompt():
    """On the repo's own card files and skill file, which have the fields the assign stage reads."""
    profiles, styles, catalog = (
        json.loads((PROJECT / path).read_text()) for path in layout.CARDS.values()
    )
    docs = [
        {
            "sha256": f"s{n}",
            "domain": domain,
            "document_type": "report",
            "pdf": "x.pdf",
            "document_manifest": "m.json",
            "pages": 12,
        }
        for n, domain in enumerate(["Construction", "Legal", "Finance/Investing"])
    ]
    first = {}
    for conditioning in (OFF, SKILLS, FAILURES, BOTH):
        pairs = sdg_inputs.assign(
            docs,
            profiles,
            styles,
            conditioning,
            SETTINGS,
            catalog if conditioning["skills"] else None,
            {d["sha256"]: SPOTS["sha0"] for d in docs} if conditioning["failures"] else None,
        )
        assert len(pairs) == 3 and all(p["tuple"]["role"] and p["tuple"]["voice"] for p in pairs)
        first[pipeline.conditioned_on(conditioning)] = pairs[0]
    assert list(first) == ["none", "skills", "failures", "skills-failures"]
    both = first["skills-failures"]
    # The user draw is the same whatever the switches; only the pair id carries them.
    assert len({json.dumps(pair["tuple"], sort_keys=True) for pair in first.values()}) == 1
    assert len({pair["document_pair_id"] for pair in first.values()}) == 1
    assert len({pair["pair_id"] for pair in first.values()}) == 4
    # So are each task's rubric plan and request length, and the skills where they are drawn.
    plans, lengths = first["none"]["shape"], first["none"]["request_words"]
    assert all(
        pair["shape"] == plans and pair["request_words"] == lengths for pair in first.values()
    )
    assert len(plans) == len(lengths) == 3
    drawn = first["skills"]["modes"]["per_task"]
    assert first["none"]["modes"] == {"conditioned_on": "none"}
    assert first["skills"]["modes"] == {"conditioned_on": "skills", "per_task": drawn}
    assert first["failures"]["modes"] == {
        "conditioned_on": "failures",
        "failures": {"sweeps": 1, "parts": 2},
    }
    assert both["modes"] == {
        "conditioned_on": "skills-failures",
        "per_task": drawn,
        "failures": {"sweeps": 1, "parts": 2},
    }
    assert all(
        3 <= plan["criteria"] <= 20
        and plan["avoid"] <= 4
        and plan["implicit"] + plan["avoid"] < plan["criteria"]
        for plan in plans
    )
    # Both off: every placeholder is filled, and there is no word about what the assistant gets wrong.
    plain = pipeline.author_prompt(first["none"])
    assert f"- Task 1: about {plans[0]['criteria']} criteria" in plain
    assert f"task 1 about {lengths[0]} words, task 2 about {lengths[1]} words" in plain
    assert first["none"]["tuple"]["role"] in plain and "up to 3 distinct" in plain
    assert not re.search(r"\{[a-z_]+\}", plain.split("Private guidance")[0])
    assert not re.search(r"\{(sampled|conditioning|with)[a-z_]*\}", plain)
    assert not re.search(
        r"capabilit|hard spot|misread|failure|weaker model|strong model|assistant gets wrong|does not count|kinds? of work",
        plain,
        re.I,
    )
    listed = pipeline.skills()
    assert not any(s["name"] in plain for s in listed)
    # Without a drawn length the prompt has the general sentence.
    unplanned = {key: value for key, value in first["none"].items() if key != "request_words"}
    assert "Most requests are two to four sentences." in pipeline.author_prompt(unplanned)
    # Skills: the block describes each sampled skill in full, in the file's order, and no other skill.
    used = {i for ids in drawn for i in ids}
    block = pipeline.render_slot(first["skills"]["conditioning"])
    places = [block.find(pipeline.describe(s)) for s in listed if s["id"] in used]
    assert places and -1 not in places and places == sorted(places)
    assert not any(s["name"] + "." in block for s in listed if s["id"] not in used)
    assert "- Task 1: " in block and "{" not in block and "per_task" not in block
    assert pipeline.author_prompt(first["skills"]).replace(block + "\n\n", "") == plain
    # Both: the same block, then what the student got wrong on the document.
    slot = pipeline.render_slot(both["conditioning"])
    assert slot.startswith(block + "\n\nWhere the assistant went wrong on this document.")
    assert (
        'Sweep (Read a table or form, needs the page image; pages 2): "List every plan with its monthly premium."\n'
        '  - Plan B premium: correct is $412; the assistant said "$421" (sometimes: wrong in 2 of 4 tries)\n'
        "  - Plan C premium: correct is $388; the assistant left it out (always: wrong in 4 of 4 tries)"
    ) in slot
    assert "{" not in slot and "kinds of work above" in slot
    assert pipeline.author_prompt(both).replace(slot + "\n\n", "") == plain
    # Failures alone: the same text without the line that points at the skill block.
    alone = pipeline.render_slot(first["failures"]["conditioning"])
    assert alone.startswith("Where the assistant went wrong on this document.") and "{" not in alone
    pointer = yaml.safe_load((PROJECT / "prompts/sdg/slot-failure.yaml").read_text())["with_skills"]
    assert "kinds of work above" not in alone and slot == block + "\n\n" + alone.replace(
        "- A task is still a complete job", pointer + "- A task is still a complete job"
    )
    assert pipeline.author_prompt(first["failures"]).replace(alone + "\n\n", "") == plain
    # With no skill sampled the slot is empty and the prompt is the one with both switches off.
    empty = {"modes": {"per_task": [], "definitions": []}}
    assert pipeline.render_slot(empty) == "" and pipeline.render_slot({}) == ""
    assert pipeline.author_prompt({**first["skills"], "conditioning": empty}) == plain
    with pytest.raises(ValueError, match="needs the skill catalog"):
        sdg_inputs.assign(docs, profiles, styles, SKILLS, SETTINGS)
    with pytest.raises(ValueError, match="needs the student's hard spots"):
        sdg_inputs.assign(docs, profiles, styles, FAILURES, SETTINGS)
    with pytest.raises(ValueError, match="Unknown conditioning"):
        pipeline.render_slot({"topics": []})


def test_cost_summary_adds_up_the_hosted_calls_of_every_stage_folder_of_a_run(tmp_path):
    checks = [
        {"model": "checker", "cost": 0.002},
        {"model": "checker", "cost": 0.004},
        {"model": "checker", "cost": None},
    ]
    priced = {"calls": 3, "cost_usd": 0.006, "calls_without_cost": 1}
    assert costs.api_cost(checks) == {**priced, "by_model": {"checker": priced}}
    # A call logged without its model is still counted, and a cost that is not a number is not added.
    assert costs.api_cost([{"cost": 0.5}, {"cost": "0.5"}])["by_model"] == {
        "unknown": {"calls": 2, "cost_usd": 0.5, "calls_without_cost": 1}
    }
    root = tmp_path / "run"
    logs = {
        "author/shard-0": [{"model": "author_api", "cost": 0.25}],
        "author/shard-1": [{"model": "author_api", "cost": 0.5}],
        "verify": checks,
        "filter": [],
        ".": [{"model": "judge", "cost": 100.0}],  # a log beside the stages does not count
    }
    for folder, found in logs.items():
        write_rows(root / folder / "api-cost.jsonl", found)
    summary = costs.summarize(str(root), 20)
    assert set(summary["stages"]) == {"author", "verify", "filter"}
    # The shards of a stage are one stage.
    assert (summary["stages"]["author"]["calls"], summary["stages"]["author"]["cost_usd"]) == (
        2,
        0.75,
    )
    assert summary["stages"]["verify"] == costs.api_cost(checks)
    assert summary["stages"]["filter"] == costs.api_cost([])
    total = summary["total"]
    assert (total["calls"], total["cost_usd"], total["calls_without_cost"]) == (5, 0.756, 1)
    assert summary["kept_tasks"] == 20 and summary["cost_usd_per_kept_task"] == 0.0378
    # Without a kept task, or before any stage ran, there is a total and no cost per task.
    assert costs.summarize(root, 0)["cost_usd_per_kept_task"] is None
    assert costs.summarize(tmp_path / "not-run-yet")["total"] == costs.api_cost([])


def test_hosted_calls_are_logged_with_their_cost_header(tmp_path, monkeypatch):
    # install changes the client class; both changes are put back after the test
    monkeypatch.setattr(ModelClient, "__init__", ModelClient.__init__)
    monkeypatch.setattr(ModelClient, "_cost_log", None, raising=False)
    monkeypatch.setenv("SDG_TEST_KEY", "not-a-key")
    log = tmp_path / "api-cost.jsonl"
    costs.install(log, "verify")
    costs.install(log, "verify")  # a second call must not wrap twice

    def respond(client, headers, status=200):
        response = type("R", (), {"headers": headers, "status_code": status})()
        for hook in client.session.hooks["response"]:
            hook(response)

    endpoint = {"model": "checker", "api_base": "https://example.invalid/v1"}
    hosted = ModelClient({**endpoint, "api_key_name": "SDG_TEST_KEY"}, tmp_path, None, None)
    local = ModelClient(
        {"model": "author", "api_base": "http://node:5000/v1"}, tmp_path, None, None
    )
    assert len(hosted.session.hooks["response"]) == 1
    respond(hosted, {"x-litellm-response-cost": "0.00081"})
    respond(hosted, {}, status=503)
    respond(local, {})
    logged = [(r["stage"], r["model"], r["cost"], r["status"]) for r in rows(log)]
    assert logged == [("verify", "checker", 0.00081, 200), ("verify", "checker", None, 503)]
    assert "not-a-key" not in log.read_text()


def test_an_unusable_api_key_stops_the_client_and_is_never_shown(tmp_path, monkeypatch):
    monkeypatch.setenv("SDG_TEST_KEY", "abc\rdef")
    runtime = {"model": "m", "api_base": "http://e", "api_key_name": "SDG_TEST_KEY"}
    with pytest.raises(ValueError, match="SDG_TEST_KEY is unset or is not a usable") as error:
        ModelClient(runtime, tmp_path, None, None)
    assert "abc" not in str(error.value)
