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

"""Criteria written from the student's own graded answers.

After a task is authored, source-checked, answered by the student and graded, three more stages extend its
rubric. The request is never changed and the existing criteria keep their text, order and index.

  mine         author-model server. For each source-checked task, the author model reads the document, the
               request, the rubric and the student's graded answers (mine.yaml) and lists findings: statements
               the document contradicts or does not support, and things the request asks for that an answer
               left out. Each finding names its answers and pages. The author model writes one criterion per
               finding, within the room the rubric has (`slots`). Findings and criteria are checked by script
               (`parse_reply`); a criterion that broke a wording rule goes back to the author model once.
  mine_verify  CPU, checker: the verify operation (worker.verify) on candidates.jsonl, task rows that hold
               only the new criteria. A criterion the cited pages do not support is dropped.
  mine_grade   judge: the grade operation (worker.grade) on the student's saved answers with only the
               supported new criteria, then the merge (`extend`): the accepted criteria are appended to the
               task and the answers' grades are joined, so the filter reads the extended rubric.

The author model writes every criterion, the checker only checks, the judge only grades. A criterion is
accepted when the script checks pass, the checker finds it supported, the judge fails at least one of the
answers it was written from (`require_judge_fail`), and the extended rubric still passes the validator's
limits. A mined criterion carries `mined`: where it came from (student answers), the finding type, the attempt
ids of the answers, the claim, the reason, the pages and the expected fact.

Files (one folder per stage and shard, as the other stages):
  <mine>/units/<task_id>/mined.json      one task's record; a task with this file is not asked again
  <mine>/units/<task_id>/mine-<n>/       pass n: the rendered prompt and the saved call
  <mine>/mined.jsonl                     every task's record (findings, criteria, what the script rejected)
  <mine>/candidates.jsonl                task rows with only the new criteria: the `drafts` of mine_verify
  <mine_verify>/tasks.jsonl              the candidates with the criteria the checker supports (written by verify)
  <mine_grade>/rollouts.jsonl            the student's answers with only the new criteria, for the grader
  <mine_grade>/grading/grades.jsonl      the judge's verdicts on the new criteria (written by grade)
  <mine_grade>/all-tasks.jsonl, tasks.jsonl, grades.jsonl   what the filter reads: every task of the shard, the
                                         accepted criteria appended, and the grades on the extended rubrics
  <mine_grade>/mine-report.json          the yield: tasks read, findings, criteria added and dropped by each
                                         check, tasks unchanged, the student's pass rate on the new criteria

Settings are DEFAULTS below, overridden by `mine` in configs/sdg.yaml or in the workflow's settings. Nothing
here submits a job.
"""

import copy
import glob
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from . import inputs, pipeline
from .storage import (
    atomic_json,
    digest,
    finish,
    gather,
    in_shard,
    no_answer,
    rows,
    systemic,
    write_rows,
)
from .student_probe import fill
from .validator import AVOID, validate_task
from .validator import DEFAULTS as VALIDATOR

DEFAULTS = {
    "prompt": "mine.yaml",
    "runtime": None,  # the model that writes the criteria; None: the author's (author.runtime)
    "answers": 2,  # answers the miner reads, lowest attempt first (null: all). The others are
    # still graded on the new criteria and show how often the mistake recurs
    "min_answers": 2,  # a task with fewer graded answers is not mined
    "answer_characters": 60000,  # a longer answer is not read (a cut answer would look like an omission)
    "max_added": 4,  # criteria added per task, never beyond the validator's max_criteria
    "max_avoid_added": 3,  # of which avoid criteria, never beyond the validator's max_avoid
    "max_omissions_added": 4,  # of which criteria on omissions
    "max_attempts": 2,  # one pass, plus one with the broken wording rules
    "claim_overlap": 0.5,  # share of a quoted claim's words that must be in an answer it names
    "duplicate_overlap": 0.8,  # share of a new criterion's words found in one other criterion: a repeat
    "require_judge_fail": True,  # keep a criterion only if the judge fails an answer it was written from
}
TYPES = {
    "unsupported": "avoid",
    "omission": "explicit",
}  # finding type -> the kind of its criterion
SOURCE = "student_answers"
PLACEHOLDERS = ("pages", "request", "rubric", "answers", "limits")
WORD = re.compile(r"[^\W_]+(?:[.,]\d+)*")
COMMON = frozenset(
    "the response should avoid correctly also not a an and or of to in on at by for from with as is are be it its "
    "that this these those than then which in other words for example state stating states identify identifying "
    "list listing mention mentioning claim claiming include including".split()
)


def limits(settings):
    """The step's settings: DEFAULTS with `mine` of the run's settings on top."""
    extra = (settings or {}).get("mine") or {}
    unknown = sorted(set(extra) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown mine settings: {unknown}")
    return {**DEFAULTS, **extra}


def content_words(text):
    """The words and numbers of a sentence without the opener and the commonest words."""
    return {word for word in WORD.findall(str(text).lower()) if word not in COMMON}


def share(words, text):
    """Share of `words` that occur in `text` (0 for no words)."""
    found = set(WORD.findall(str(text).lower()))
    return len(words & found) / len(words) if words else 0.0


def student_answers(grades, count=None, characters=None):
    """The answers the miner reads, from one task's grade rows: fully graded answers with final text, lowest
    attempt first, numbered from 1. `failed` lists the rubric criteria the answer failed."""
    usable = [
        grade
        for grade in grades
        if grade.get("status") == "completed"
        and str(grade.get("final") or "").strip()
        and not (characters and len(grade["final"].strip()) > characters)
    ]
    usable.sort(key=lambda grade: int(grade["attempt_id"]))
    return [
        {
            "number": number,
            "attempt_id": grade["attempt_id"],
            "text": grade["final"].strip(),
            "failed": [
                check["index"] for check in grade.get("evaluations") or [] if not check["passed"]
            ],
        }
        for number, grade in enumerate(usable[:count] if count else usable, 1)
    ]


def slots(task, settings):
    """How many criteria the task's rubric can still take: {"avoid", "explicit", "total"}.

    The caps of this step, inside what the validator allows, so an extended rubric never fails `sized`."""
    rule, validator = limits(settings), {**VALIDATOR, **(settings.get("validator") or {})}
    criteria = task["verifier_metadata"]["criteria"]
    avoid = sum(str(c.get("criterion", "")).strip().startswith(AVOID) for c in criteria)
    total = max(0, min(rule["max_added"], validator["max_criteria"] - len(criteria)))
    return {
        "avoid": max(0, min(rule["max_avoid_added"], total, validator["max_avoid"] - avoid)),
        "explicit": min(rule["max_omissions_added"], total),
        "total": total,
    }


def limit_lines(room):
    """The sentence that tells the writer how many criteria the rubric can take."""

    def count(number, noun):
        return f"{number} {noun}" if number != 1 else f"1 {noun.replace('criteria', 'criterion')}"

    if not room["avoid"]:
        return (
            "This rubric has no room for another avoid criterion: list the unsupported findings and write "
            f"no criterion on them. Write at most {count(room['explicit'], 'criteria')} on omissions."
        )
    return (
        f"Write at most {count(room['avoid'], 'criteria')} on unsupported findings and at most "
        f"{count(room['explicit'], 'criteria')} on omissions, at most {room['total']} in all."
    )


def mine_prompt(task, answers, pages, settings, prompts=pipeline.PROMPTS):
    """The mining request for one task: its request, its rubric, the student's answers with the criteria each
    one failed, and how many criteria may be added. The document's text and page images are sent beside it."""
    rule, meta = limits(settings), task["verifier_metadata"]
    text = yaml.safe_load((Path(prompts) / rule["prompt"]).read_text())["user"]
    missing = [name for name in PLACEHOLDERS if text.count("{" + name + "}") != 1]
    if missing:
        raise ValueError(f"The mining prompt must contain each of these once: {missing}")
    rubric = "\n".join(
        f"{c['index']}. {c['criterion']} [{c.get('kind')}]" for c in meta["criteria"]
    )
    blocks = []
    for answer in answers:
        failed = ", ".join(str(index) for index in answer["failed"])
        blocks.append(
            f"<answer_{answer['number']}>\n{answer['text']}\n</answer_{answer['number']}>\n"
            f"Answer {answer['number']} "
            + (f"failed criteria: {failed}." if failed else "failed no criterion.")
        )
    return fill(
        text,
        pages=f"{pages} page{'' if pages == 1 else 's'}",
        request=meta["prompt"],
        rubric=rubric,
        answers="\n\n".join(blocks),
        limits=limit_lines(slots(task, settings)),
    )


def check_finding(item, position, answers, page_count, rule):
    """(finding, None) when one listed finding passes the script checks, else (None, the rule it broke).

    A finding names answers that were shown, quotes or paraphrases the claim, gives a reason and cites pages of
    this document. An unsupported finding stays only on the named answers that contain the claim's words."""
    if not isinstance(item, dict):
        return None, "not an object"
    if item.get("type") not in TYPES:
        return None, "type must be unsupported or omission"
    named = item.get("answers", item.get("answer"))
    named = [named] if type(named) is int else named
    if (
        not isinstance(named, list)
        or not named
        or any(type(n) is not int or n not in answers for n in named)
    ):
        return None, "answers must be numbers of the answers shown"
    if not isinstance(item.get("claim"), str) or not item["claim"].strip():
        return None, "no claim"
    if not isinstance(item.get("why"), str) or not item["why"].strip():
        return None, "no reason"
    pages = item.get("pages")
    if (
        not isinstance(pages, list)
        or not pages
        or any(type(p) is not int or not 1 <= p <= page_count for p in pages)
    ):
        return None, "pages must be 1-based PDF positions of this document"
    named = sorted(set(named))
    if item["type"] == "unsupported":
        words = content_words(item["claim"])
        named = [n for n in named if share(words, answers[n]["text"]) >= rule["claim_overlap"]]
        if not named:
            return None, "the claim is not in the answers it names"
    return {
        "n": item["n"] if type(item.get("n")) is int else position,
        "type": item["type"],
        "answers": named,
        "attempts": [answers[n]["attempt_id"] for n in named],
        "claim": item["claim"].strip(),
        "why": item["why"].strip(),
        "pages": sorted(set(pages)),
    }, None


def repeated(text, others, threshold):
    """The first of `others` that already holds most of this criterion's words, or None."""
    words = content_words(text)
    return next((other for other in others if share(words, other) >= threshold), None)


def parse_reply(reply, task, answers, page_count, settings):
    """Script checks on one mining reply.

    Returns {"findings", "rejected_findings", "criteria", "rejected_criteria"}. `criteria` are rows in the rubric
    format (index from 1, criterion, kind, evidence_pages, needs_visual)
    with the `mined` provenance. A criterion is accepted when it rests on an accepted finding no other criterion
    used, passes the validator's wording rules for its kind, does not repeat another criterion, and fits the
    caps (`slots`), in the order written. A rejected criterion has `fixable` when rewording could save it.
    """
    if not isinstance(reply, dict) or not isinstance(reply.get("findings"), list):
        raise ValueError("The mining reply has no list of findings")
    rule, room = limits(settings), slots(task, settings)
    shown = {answer["number"]: answer for answer in answers}
    findings, rejected_findings = {}, []
    for position, item in enumerate(reply["findings"], 1):
        finding, problem = check_finding(item, position, shown, page_count, rule)
        if finding and finding["n"] not in findings:
            findings[finding["n"]] = finding
        else:
            rejected_findings.append(
                {
                    "position": position,
                    "problem": problem or "a second finding with this n",
                    "finding": item,
                }
            )
    existing = [c["criterion"] for c in task["verifier_metadata"]["criteria"]]
    wording = {**(settings.get("validator") or {}), "min_criteria": 1, "max_page_count": page_count}
    criteria, rejected, used, counts = [], [], set(), Counter()
    listed = reply.get("criteria") if isinstance(reply.get("criteria"), list) else []
    for item in listed:
        named = item.get("finding") if isinstance(item, dict) else None
        finding = findings.get(named) if type(named) is int else None
        problems, fixable = [], False
        if finding is None:
            problems = ["rests on no accepted finding"]
        elif finding["n"] in used:
            problems = ["a second criterion on one finding"]
        else:
            kind = TYPES[finding["type"]]
            text = item.get("criterion")
            row = {
                "criterion": text.strip() if isinstance(text, str) else text,
                "kind": kind,
                "evidence_pages": item.get("evidence_pages"),
                "needs_visual": item.get("needs_visual"),
            }
            broken = [
                problem.split(": ", 1)[1]
                for problem in validate_task({"request": "-", "criteria": [row]}, wording)
                if problem.startswith("1: ")
            ]
            if broken:
                problems, fixable = [reworded(problem, finding["type"]) for problem in broken], True
            else:
                duplicate = repeated(
                    row["criterion"],
                    existing + [c["criterion"] for c in criteria],
                    rule["duplicate_overlap"],
                )
                if duplicate:
                    problems = [f"repeats a criterion: {duplicate[:120]}"]
                elif len(criteria) >= room["total"] or counts[kind] >= room[kind]:
                    problems = ["over the cap"]
        if problems:
            rejected.append(
                {
                    "finding": named if type(named) is int else None,
                    "criterion": item.get("criterion") if isinstance(item, dict) else item,
                    "problems": problems,
                    "fixable": fixable,
                }
            )
            continue
        used.add(finding["n"])
        counts[kind] += 1
        number = len(criteria) + 1
        criteria.append(
            {
                "index": number,
                **row,
                "mined": {
                    "from": SOURCE,
                    "finding": finding["type"],
                    "answers": finding["attempts"],
                    "claim": finding["claim"],
                    "why": finding["why"],
                    "pages": finding["pages"],
                    "expected": item["expected"].strip()
                    if isinstance(item.get("expected"), str)
                    else None,
                    "candidate": number,
                },
            }
        )
    return {
        "findings": list(findings.values()),
        "rejected_findings": rejected_findings,
        "criteria": criteria,
        "rejected_criteria": rejected,
    }


def reworded(problem, finding_type):
    """A validator problem in the writer's terms (the writer does not set the kind; the finding type does)."""
    if problem.startswith("kind mismatch"):
        return (
            f'a criterion on an unsupported finding starts "{AVOID}"'
            if finding_type == "unsupported"
            else f'a criterion on an omission does not start "{AVOID}"'
        )
    return problem


def retry_feedback(parsed, reply, settings, prompts=pipeline.PROMPTS):
    """The text appended for the second pass: the wording rules each fixable criterion broke, then the reply."""
    text = yaml.safe_load((Path(prompts) / limits(settings)["prompt"]).read_text())["feedback"]
    lines = "\n".join(
        f"- criterion on finding {r['finding']}: {problem}"
        for r in parsed["rejected_criteria"]
        if r["fixable"]
        for problem in r["problems"]
    )
    return "\n\n" + fill(text, problems=lines, previous=json.dumps(reply, ensure_ascii=False))


def mine_task(config, task, grades, unit):
    """Mine one task and save its record to <unit>/mined.json. Returns the record.

    A task with too few graded answers, or whose rubric has no room, is recorded and no model is asked."""
    from .calls import rendered_call

    settings, prompts = config["settings"], config.get("prompts_dir", pipeline.PROMPTS)
    rule, meta = limits(settings), task["verifier_metadata"]
    answers = student_answers(grades, rule["answers"], rule["answer_characters"])
    room = slots(task, settings)
    record = {
        "task_id": meta["task_id"],
        "document_id": task["document_id"],
        "conditioned_on": (task["source"].get("sdg") or {}).get("conditioned_on"),
        "answers_read": [a["attempt_id"] for a in answers],
        "room": room,
        "passes": 0,
        "skipped": None,
        "findings": [],
        "rejected_findings": [],
        "criteria": [],
        "rejected_criteria": [],
    }
    if len(answers) < rule["min_answers"]:
        record["skipped"] = "too few graded answers"
    elif not room["total"]:
        record["skipped"] = "the rubric has no room"
    else:
        pages, source, images = inputs.document_inputs(
            {"document_manifest": meta["document_manifest"]}, unit / "pages"
        )
        prompt, feedback = mine_prompt(task, answers, len(pages), settings, prompts), ""
        for attempt in range(1, rule["max_attempts"] + 1):
            try:
                reply = rendered_call(
                    config,
                    unit / f"mine-{attempt}",
                    "mine.yaml",
                    prompt + feedback,
                    {"document_text": source},
                    images,
                    rule["runtime"] or settings["author"]["runtime"],
                )
                parsed = parse_reply(reply, task, answers, len(pages), settings)
            except Exception as error:
                if attempt == 1:
                    raise
                record["retry_error"] = repr(error)[
                    :300
                ]  # the rewording pass failed: the first pass stands
                break
            record.update(parsed, passes=attempt)
            if not any(rejected["fixable"] for rejected in parsed["rejected_criteria"]):
                break
            feedback = retry_feedback(parsed, reply, settings, prompts)
    atomic_json(unit / "mined.json", record)
    return record


def identity(config):
    """What a mine folder's records depend on: the step's settings, the prompt text, the writer and the caps'
    source (the validator's limits). A folder made with anything else is refused, never mixed."""
    settings = config["settings"]
    rule = limits(settings)
    runtime = rule["runtime"] or settings["author"]["runtime"]
    prompt = (Path(config.get("prompts_dir", pipeline.PROMPTS)) / rule["prompt"]).read_text()
    return {
        "mine": rule,
        "prompt_sha256": digest(prompt),
        # the checkpoint behind the served name, when the workflow names one; a hosted writer by its model
        "writer": (config.get("author_model") if runtime == "author" else None)
        or settings["models"]["runtimes"][runtime]["model"],
        "validator": settings.get("validator"),
    }


def candidate_row(task, criteria):
    """The task row the source check reads for the new criteria: the same request and document, only the new
    criteria, and not yet verified (the verify operation sets that when the pages support them)."""
    row = copy.deepcopy(task)
    row["verifier_metadata"]["criteria"] = copy.deepcopy(criteria)
    for key in ("source_review", "dropped_criteria", "optional_criteria"):
        row["source"].pop(key, None)
    row["source"]["source_verified"] = False
    row["source"]["mine_candidate"] = True
    return row


def mine(config):
    """Mine every source-checked task of the shard. Runs beside the author-model server. Resumable per task."""
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    started, errors, records = time.time(), [], []
    made_with = identity(config)
    if (output / "mine.json").exists():
        saved = json.loads((output / "mine.json").read_text())
        if saved != made_with:
            changed = sorted(
                key for key in {*saved, *made_with} if saved.get(key) != made_with.get(key)
            )
            raise ValueError(
                f"{output} was mined with another {', '.join(changed)}; use a new run folder, or "
                "remove this one"
            )
    else:
        atomic_json(output / "mine.json", made_with)
    shard = config.get("shard", [0, 1])
    tasks = [
        task
        for task in rows(config["tasks"])
        if in_shard(task["verifier_metadata"]["task_id"], shard)
    ]
    grades = defaultdict(list)
    for grade in rows(config["grades"]):
        grades[grade["task_id"]].append(grade)

    def one(task):
        task_id = task["verifier_metadata"]["task_id"]
        unit = output / "units" / task_id
        unit.mkdir(parents=True, exist_ok=True)
        saved = unit / "mined.json"
        return (
            json.loads(saved.read_text())
            if saved.exists()
            else mine_task(config, task, grades[task_id], unit)
        )

    with ThreadPoolExecutor(config.get("concurrency", 64)) as pool:
        futures = {pool.submit(one, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except (
                Exception
            ) as error:  # one task's failure is recorded, not retried; its rubric stays as it is
                errors.append(
                    {
                        "task_id": futures[future]["verifier_metadata"]["task_id"],
                        "error": repr(error),
                        "no_answer": no_answer(error),
                    }
                )
    records.sort(key=lambda record: record["task_id"])
    by_id = {record["task_id"]: record for record in records}
    write_rows(output / "mined.jsonl", records)
    write_rows(
        output / "candidates.jsonl",
        [
            candidate_row(task, by_id[task["verifier_metadata"]["task_id"]]["criteria"])
            for task in tasks
            if by_id.get(task["verifier_metadata"]["task_id"], {}).get("criteria")
        ],
    )
    summary = {
        "conditioned_on": config.get("conditioned_on"),
        **mined_counts(records),
        "errors": errors,
        "seconds": time.time() - started,
    }
    down = sum(error["no_answer"] for error in errors)
    failed = systemic(down, len(tasks)) and "Systemic mining errors; see failure.json"
    return finish(output, summary, failed)


def mined_counts(records):
    """The mine stage's part of the yield, from its records."""
    records = list(records)
    return {
        "tasks_read": len(records),
        "tasks_asked": sum(record["passes"] > 0 for record in records),
        "tasks_skipped": dict(
            Counter(record["skipped"] for record in records if record["skipped"])
        ),
        "passes": dict(
            sorted(Counter(record["passes"] for record in records if record["passes"]).items())
        ),
        "findings": dict(
            Counter(finding["type"] for record in records for finding in record["findings"])
        ),
        "findings_rejected": dict(
            Counter(r["problem"] for record in records for r in record["rejected_findings"])
        ),
        "criteria_written": sum(
            len(record["criteria"]) + len(record["rejected_criteria"]) for record in records
        ),
        "criteria_dropped_by_script": dict(
            Counter(
                r["problems"][0].split(":")[0]
                for record in records
                for r in record["rejected_criteria"]
            )
        ),
        "criteria_to_check": sum(len(record["criteria"]) for record in records),
        "tasks_with_candidates": sum(bool(record["criteria"]) for record in records),
    }


def untouched(before, after):
    """True when `after` has the request, the model input and every existing criterion of `before` unchanged."""
    old = before["verifier_metadata"]["criteria"]
    return (
        after["verifier_metadata"]["prompt"] == before["verifier_metadata"]["prompt"]
        and after["responses_create_params"] == before["responses_create_params"]
        and after["verifier_metadata"]["criteria"][: len(old)] == old
    )


def extend(task, criteria, grades, new_grades, settings):
    """One task with its accepted mined criteria appended, and its answers' grades on the extended rubric.

    criteria    the task's new criteria that passed the source check (the checked candidate's rows);
    grades      the task's rows of the grade stage (the existing rubric);
    new_grades  the same answers graded on `criteria` alone (index = position in `criteria`).
    Returns (task, grades, outcome). A criterion is kept when the judge fails at least one of the answers it was
    written from (`require_judge_fail`) and the extended rubric still passes the validator. A criterion every
    answer fails is kept and counted. When a graded answer has no complete grade on the new criteria the task
    and its grades are returned as they were: a rubric is never extended on part of the answers.
    """
    rule, meta = limits(settings), task["verifier_metadata"]
    old = meta["criteria"]
    outcome = {
        "task_id": meta["task_id"],
        "checked": len(criteria),
        "added": [],
        "dropped": [],
        "unchanged": None,
    }
    if not criteria:
        outcome["unchanged"] = "no new criterion passed the checks"
        return task, grades, outcome
    graded = [grade for grade in grades if grade.get("status") == "completed"]
    new = {str(grade["attempt_id"]): grade for grade in new_grades}
    verdicts = {}
    for grade in graded:
        other = new.get(str(grade["attempt_id"]))
        if grade.get("num_criteria") != len(old) or len(grade.get("evaluations") or []) != len(old):
            outcome["unchanged"] = "the saved grades do not match the rubric"
        elif (
            not other
            or other.get("status") != "completed"
            or sorted(check["index"] for check in other.get("evaluations") or [])
            != list(range(1, len(criteria) + 1))
        ):
            outcome["unchanged"] = "the new criteria were not graded on every answer"
        if outcome["unchanged"]:
            return task, grades, outcome
        verdicts[str(grade["attempt_id"])] = {
            check["index"]: check for check in other["evaluations"]
        }
    if not graded:
        outcome["unchanged"] = "no graded answer"
        return task, grades, outcome
    limit = {
        **(settings.get("validator") or {}),
        "max_page_count": task["source"].get("source_pages"),
    }
    baseline = set(validate_task({"request": meta["prompt"], "criteria": old}, limit))
    kept = []
    for position, criterion in enumerate(criteria, 1):
        failed = sorted(
            attempt for attempt in verdicts if not verdicts[attempt][position]["passed"]
        )
        written_from = {str(attempt) for attempt in criterion["mined"]["answers"]}
        row = {
            key: value for key, value in copy.deepcopy(criterion).items() if key != "authored_index"
        }
        row["index"] = len(old) + len(kept) + 1
        entry = {
            "candidate": criterion["mined"].get("candidate"),
            "kind": row["kind"],
            "finding": row["mined"]["finding"],
        }
        if rule["require_judge_fail"] and not written_from & set(failed):
            outcome["dropped"].append(
                {**entry, "reason": "the judge passed the answers it was written from"}
            )
            continue
        problems = set(
            validate_task(
                {"request": meta["prompt"], "criteria": old + [r for r, _ in kept] + [row]}, limit
            )
        )
        if problems - baseline:
            outcome["dropped"].append(
                {**entry, "reason": "the rubric limits", "problems": sorted(problems - baseline)}
            )
            continue
        kept.append((row, position))
        outcome["added"].append(
            {
                **entry,
                "index": row["index"],
                "failed_by": failed,
                "passed_by": sorted(set(verdicts) - set(failed)),
                "written_from": sorted(written_from),
            }
        )
    if not kept:
        outcome["unchanged"] = "no new criterion passed the checks"
        return task, grades, outcome
    extended = copy.deepcopy(task)
    extended["verifier_metadata"]["criteria"] = copy.deepcopy(old) + [row for row, _ in kept]
    extended["source"].setdefault("sdg", {})["mined"] = {
        "from": SOURCE,
        "added": len(kept),
        "checked": len(criteria),
        "criteria_before": len(old),
        "dropped": outcome["dropped"],
    }
    if not untouched(task, extended):
        raise RuntimeError(
            f"The merge changed the request or an existing criterion of {meta['task_id']}"
        )
    merged = []
    for grade in grades:
        row = copy.deepcopy(grade)
        row["num_criteria"] = len(old) + len(kept)
        if grade.get("status") == "completed":
            extra = verdicts[str(grade["attempt_id"])]
            row["evaluations"] = list(row["evaluations"]) + [
                {**extra[position], "index": criterion["index"], "mined": True}
                for criterion, position in kept
            ]
            row["passed"] = [check["passed"] for check in row["evaluations"]]
            row["mean"] = sum(row["passed"]) / len(row["passed"])
            row["strict"] = all(row["passed"])
        merged.append(row)
    return extended, merged, outcome


def mine_grade(config):
    """Grade the student's saved answers on the new criteria the source check supports, append the accepted
    ones to their tasks and write what the filter reads. Only new criteria are sent to the judge."""
    from . import worker

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings, started = config["settings"], time.time()
    tasks = rows(config["all_tasks"])
    # `mined` names one file per shard of the mine stage. A stage before this one that left nothing: fail.
    missing = [name for name in ("mined", "checked", "grades") if not glob.glob(str(config[name]))]
    if missing:
        finish(output, {"missing_inputs": missing}, f"Missing inputs: {missing}")
    # Candidates whose source check failed (the check stage's errors) were not checked, not dropped.
    done = Path(config["checked"]).with_name("completion.json")
    errors = json.loads(done.read_text()).get("errors", []) if done.exists() else []
    saved = {name: gather(config[name]) for name in ("mined", "checked", "grades")}
    records = {record["task_id"]: record for record in saved["mined"]}
    checked = {
        task["verifier_metadata"]["task_id"]: task["verifier_metadata"]["criteria"]
        for task in saved["checked"]
    }
    checked = {task_id: criteria for task_id, criteria in checked.items() if criteria}
    grades = defaultdict(list)
    for grade in saved["grades"]:
        grades[grade["task_id"]].append(grade)
    # The student's answers again, each with only its task's new criteria: the grader's input.
    completed = {
        (g["task_id"], g["attempt_id"]): g for g in saved["grades"] if g["status"] == "completed"
    }
    answers = []
    with Path(config["rollouts"]).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row["verifier_metadata"]
            task_id = meta["task_id"]
            grade = completed.get((task_id, row["_ng_rollout_index"]))
            if task_id not in checked or not grade:
                continue
            # A profile verdict includes one full judge prompt per criterion. The new rubric
            # needs only the saved answer. Do not carry stale verdicts into the new grading.
            if "criterion_evaluations" in row:
                if digest(row) != grade["rollout_sha256"]:
                    raise ValueError("Profile rollout changed after grading")
                row.pop("criterion_evaluations")
            meta["criteria"] = checked[task_id]
            answers.append(row)
    write_rows(output / "rollouts.jsonl", answers)
    grading = None
    if answers:
        grading, failed = worker.grading_summary(
            {**config, "rollouts": str(output / "rollouts.jsonl")}
        )
        if failed:  # nothing is merged from a grading that mostly failed
            finish(output, {"grading": grading}, failed)
    new = defaultdict(list)
    for grade in rows(output / "grading/grades.jsonl") if answers else []:
        new[grade["task_id"]].append(grade)
    results, merged, outcomes, unread = [], [], [], 0
    for task in tasks:
        task_id = task["verifier_metadata"]["task_id"]
        if task_id not in records:  # not source-checked, or its mining call failed: as it was
            unread += bool(task["source"].get("source_verified"))
            results.append(task)
            merged += grades[task_id]
            continue
        extended, graded, outcome = extend(
            task, checked.get(task_id, []), grades[task_id], new[task_id], settings
        )
        results.append(extended)
        merged += graded
        outcomes.append(outcome)
    write_rows(output / "all-tasks.jsonl", results)
    write_rows(
        output / "tasks.jsonl", [task for task in results if task["source"].get("source_verified")]
    )
    write_rows(output / "grades.jsonl", merged)
    summary = {
        "conditioned_on": config.get("conditioned_on"),
        **report(records.values(), outcomes, {error["task_id"] for error in errors}),
        "checked_tasks_without_record": unread,
        "settings": limits(settings),
        "grading": grading,
        "seconds": time.time() - started,
    }
    atomic_json(output / "mine-report.json", summary)
    return finish(output, summary)


NOT_GRADED = (
    "the new criteria were not graded on every answer",
    "the saved grades do not match the rubric",
    "no graded answer",
)


def report(records, outcomes, errored=()):
    """The yield of the three stages for one shard: tasks read, findings, criteria added, criteria dropped by
    each check, tasks unchanged, and how the student's answers do on the added criteria. The criteria of the
    tasks in `errored` (the source check failed on them) count as not checked, not as dropped."""
    records = list(records)
    counts = mined_counts(records)
    by_task = {outcome["task_id"]: outcome for outcome in outcomes}
    read = {
        record["task_id"]: {str(attempt) for attempt in record["answers_read"]}
        for record in records
    }
    added = [(outcome["task_id"], entry) for outcome in outcomes for entry in outcome["added"]]
    dropped = Counter(entry["reason"] for outcome in outcomes for entry in outcome["dropped"])
    rates = {}
    for name, inside in (("answers_read", True), ("answers_held_out", False)):
        verdicts = [
            attempt in entry["passed_by"]
            for task_id, entry in added
            for attempt in entry["passed_by"] + entry["failed_by"]
            if (attempt in read[task_id]) == inside
        ]
        rates[name] = {
            "verdicts": len(verdicts),
            "pass_rate": round(sum(verdicts) / len(verdicts), 3) if verdicts else None,
        }
    unchanged = Counter()
    for record in records:
        outcome = by_task.get(record["task_id"])
        if not (outcome and outcome["added"]):
            unchanged[
                records_skip(record) or (outcome["unchanged"] if outcome else "not merged")
            ] += 1
    supported = sum(outcome["checked"] for outcome in outcomes)
    unchecked = sum(len(r["criteria"]) for r in records if r["task_id"] in errored)
    return {
        **counts,
        "criteria_dropped_by_check": counts["criteria_to_check"] - supported - unchecked,
        "criteria_not_checked": unchecked,
        "criteria_dropped_by_judge": dropped["the judge passed the answers it was written from"],
        "criteria_dropped_by_rubric_limits": dropped["the rubric limits"],
        "criteria_not_graded": sum(
            outcome["checked"] for outcome in outcomes if outcome["unchanged"] in NOT_GRADED
        ),
        "criteria_added": len(added),
        "criteria_added_by_kind": dict(Counter(entry["kind"] for _, entry in added)),
        "criteria_added_failed_by_every_answer": sum(not entry["passed_by"] for _, entry in added),
        "tasks_extended": sum(bool(outcome["added"]) for outcome in outcomes),
        "tasks_unchanged": sum(unchanged.values()),
        "tasks_unchanged_why": dict(unchanged),
        "student_pass_rate_on_added": rates,
    }


def records_skip(record):
    """Why the mine stage wrote no candidate for a task, or None when it did."""
    if record["skipped"]:
        return record["skipped"]
    if not record["findings"]:
        return "no finding"
    if not record["criteria"]:
        return "no criterion passed the script checks"
    return None
