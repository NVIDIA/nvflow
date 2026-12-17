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

"""Task criteria: which authored tasks are kept, and the selection.

Five criteria, each decided from saved results (no model is called here):
  verified            the source check supported the task's criteria on their cited pages;
  sized               the rubric passes the script checks (validator) as it stands after the source check;
  teacher_solves      one of the teacher's first `teacher.max_attempts` answers scores `teacher.minimum_score`;
  student_not_always  at least `criteria.student_min_failing_answers` of the student's answers miss a criterion;
  student_varies      the student's answers differ in reward (`criteria.reward_spread`).
Reward is the share of criteria an answer passes. An answer that was cut off or has no final text counts as
reward 0 by default. With student.min_graded_answers set, only graded answers count.
An answer the judge could not grade is missing. `criteria.enabled` lists the criteria that decide;
an empty list keeps every task.
"""

import random
import statistics
from collections import Counter

from .validator import validate_task

CRITERIA = ("verified", "sized", "teacher_solves", "student_not_always", "student_varies")


def reward(grade):
    """Share of criteria passed, 0 for an answer without final text, None when the judge did not finish."""
    if grade.get("status") == "incomplete":
        return 0.0
    checks, count = grade.get("evaluations") or [], grade.get("num_criteria") or 0
    if grade.get("status") != "completed" or not count or len(checks) != count:
        return None
    return sum(bool(check["passed"]) for check in checks) / count


def collect(tasks, teacher=(), student=(), settings=None):
    """One record per task with the evidence each criterion needs.

    tasks    task rows of the author or source-check stage;
    teacher  rows of the adaptive teacher's selection.jsonl (task_id, attempts with score);
    student  rows of the student's grades.jsonl (task_id, attempt_id, status, evaluations, num_criteria).
    """
    limits = (settings or {}).get("validator")
    student_config = (settings or {}).get("student", {})
    minimum = student_config.get("min_graded_answers")
    if minimum is not None and (
        type(minimum) is not int or not 1 <= minimum <= student_config["answers"]
    ):
        raise ValueError("student.min_graded_answers must be an integer from 1 to student.answers")
    attempts = {row["task_id"]: row.get("attempts") or [] for row in teacher}
    answers = {}
    for grade in student:
        value = reward(grade)
        if minimum is not None and grade.get("status") != "completed":
            value = None
        answers.setdefault(grade["task_id"], []).append((str(grade["attempt_id"]), value))
    records = []
    for task in tasks:
        meta, source = task["verifier_metadata"], task["source"]
        task_id = meta["task_id"]
        rubric = {"request": meta["prompt"], "criteria": meta["criteria"]}
        pages = source.get("source_pages")
        problems = validate_task(rubric, {**(limits or {}), "max_page_count": pages})
        records.append(
            {
                "task_id": task_id,
                "document_id": task["document_id"],
                "conditioned_on": (source.get("sdg") or {}).get("conditioned_on"),
                "criteria": len(meta["criteria"]),
                "verified": bool(source.get("source_verified")),
                "mined_criteria": sum(
                    bool(c.get("mined")) for c in meta["criteria"]
                ),  # added by the mine stages
                "validator_problems": problems,
                "teacher_scores": (
                    [a.get("score") for a in sorted(attempts[task_id], key=lambda a: a["attempt"])]
                    if task_id in attempts
                    else None
                ),
                "student_rewards": (
                    [value for _, value in sorted(answers[task_id])] if task_id in answers else None
                ),
            }
        )
    return records


def spread(rewards, measure):
    if measure == "range":
        return max(rewards) - min(rewards)
    if measure == "sd":
        return statistics.pstdev(rewards)
    raise ValueError(f"Unknown reward spread measure: {measure}")


def judge(record, settings):
    """{criterion: True, False or None}. None means the evidence is missing; a missing enabled criterion fails."""
    teacher, student, rule = settings["teacher"], settings["student"], settings["criteria"]
    result = {"verified": record["verified"], "sized": not record["validator_problems"]}
    scores = (record.get("teacher_scores") or [])[: teacher["max_attempts"]]
    tried = [s for s in scores if s is not None]
    # No graded attempt (the teacher's calls failed) is no evidence, not a fail.
    result["teacher_solves"] = any(s >= teacher["minimum_score"] for s in tried) if tried else None
    rewards = [r for r in (record.get("student_rewards") or []) if r is not None]
    minimum = student.get("min_graded_answers") or student["answers"]
    if len(rewards) < minimum:
        result["student_not_always"] = result["student_varies"] = None
    else:
        rewards = rewards[: student["answers"]]
        result["student_not_always"] = (
            sum(r < 1 for r in rewards) >= rule["student_min_failing_answers"]
        )
        result["student_varies"] = (
            spread(rewards, rule["reward_spread"]["measure"]) >= rule["reward_spread"]["minimum"]
        )
    return result


def select(records, settings):
    """Decide every task, draw the selection and report the yield.

    Returns (decisions, selected task ids, report). The draw is a seeded shuffle of the kept tasks; no score
    ranks them.
    """
    rule, chosen = settings["criteria"], settings["selection"]
    enabled = list(rule["enabled"])
    unknown = set(enabled) - set(CRITERIA)
    if unknown:
        raise ValueError(f"Unknown criteria: {sorted(unknown)}")
    decisions = []
    for record in sorted(records, key=lambda r: r["task_id"]):
        verdicts = judge(record, settings)
        failed = [name for name in enabled if verdicts[name] is not True]
        decisions.append({**record, "verdicts": verdicts, "failed": failed, "kept": not failed})
    most = max((len(d.get("student_rewards") or []) for d in decisions), default=0)
    if 0 < most < settings["student"]["answers"] and {"student_not_always", "student_varies"} & set(
        enabled
    ):
        raise ValueError(
            f"Tasks have at most {most} student answers, fewer than student.answers "
            f"({settings['student']['answers']}); set it to the workflow's student_rollout.num_repeats"
        )
    kept = [d for d in decisions if d["kept"]]
    order = list(kept)
    random.Random(chosen["seed"]).shuffle(order)
    cap, per_document, selected = chosen.get("max_tasks_per_document"), Counter(), []
    for decision in order:
        if len(selected) >= chosen["count"]:
            break
        if cap and per_document[decision["document_id"]] >= cap:
            continue
        per_document[decision["document_id"]] += 1
        selected.append(decision["task_id"])
    # The funnel applies the enabled criteria in pipeline order; `alone` is each criterion by itself.
    funnel, remaining = [], decisions
    for name in [c for c in CRITERIA if c in enabled]:
        remaining = [d for d in remaining if d["verdicts"][name] is True]
        funnel.append({"criterion": name, "remaining": len(remaining)})
    authored = len(decisions)
    report = {
        "conditioned_on": sorted({d["conditioned_on"] for d in decisions if d["conditioned_on"]}),
        "enabled": enabled,
        "authored_tasks": authored,
        "documents": len({d["document_id"] for d in decisions}),
        "kept_tasks": len(kept),
        "selected_tasks": len(selected),
        "requested_tasks": chosen["count"],
        "short_by": max(0, chosen["count"] - len(selected)),
        "funnel": funnel,
        "alone": {
            name: {
                "pass": sum(d["verdicts"][name] is True for d in decisions),
                "fail": sum(d["verdicts"][name] is False for d in decisions),
                "no_evidence": sum(d["verdicts"][name] is None for d in decisions),
            }
            for name in CRITERIA
        },
        "authored_per_1000_kept": round(1000 * authored / len(kept), 1) if kept else None,
        "mined": {
            "kept_tasks_extended": sum(d.get("mined_criteria", 0) > 0 for d in kept),
            "criteria_in_kept_tasks": sum(d.get("mined_criteria", 0) for d in kept),
        },
        "thresholds": {
            "teacher": settings["teacher"],
            "student": settings["student"],
            "criteria": rule,
            "selection": chosen,
            "validator": settings.get("validator"),
        },
    }
    return decisions, selected, report
