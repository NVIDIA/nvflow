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

"""Worker operations of task generation. Each runs inside one job; nothing here submits a job.

  assign      no model: check the prepared documents, then draw each document's cards and the value of
              the author prompt's slot.
  sweeps, confirm, score   failure conditioning (student_probe): the author model writes sweeps, the judge scores
              the student's answers part by part; the misses are the document's hard spots.
  author      the author model writes up to N tasks per document from the author prompt
              (pipeline.author_prompt). Each rubric runs through the script checks (validator); failures go
              back to the author, at most `author.max_attempts` passes per document.
  verify      the checker model checks every criterion against its cited pages and keeps the supported ones
              (source_check.keep_supported_criteria).
  teacher     up to three answers per task from the teacher model, each graded as it finishes (teacher).
  grade       import Gym's inline verdicts, or grade saved answers for runs without an inline judge.
  mine, mine_grade   rubric extension (mining): criteria from the student's graded answers. The author model writes
              criteria on what the answers got wrong; `verify` checks them; mine_grade grades the saved
              answers on them and merges.
  filter      the task criteria and the selection (task_filter); no model.

The student's answers come from NVFlow's Gym collection (the `profile` and `probe` stages of
workflows/sdg/). Every operation logs its hosted model calls with their cost to <output_dir>/api-cost.jsonl
(costs). An operation gets its config from its name and the workflow's `run` mapping (layout.stage_config):

    python3 -m nvgdp_pdf.sdg.worker --operation verify --run '{"run_dir": "..."}'
"""

import argparse
import copy
import glob
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from . import inputs, mining, pipeline, student_probe, task_filter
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
from .validator import shape, validate_task, validate_tasks


def draft(config, pair, unit):
    """Author one document's tasks, retrying with the validator's findings. Returns the draft task rows."""
    from .calls import rendered_call, task_row

    settings = config["settings"]
    count = settings["assign"]["tasks_per_document"]
    document = pair["document"]
    pages, source, images = inputs.document_inputs(document, unit / "pages")
    document = {**document, "pages": len(pages)}
    files = pipeline.prompt_files(settings)
    prompt = pipeline.author_prompt(pair, count, config.get("prompts_dir", pipeline.PROMPTS), files)
    limits = {**settings["validator"], "max_page_count": len(pages)}
    feedback, history, tasks, problems = "", [], [], {}
    checks = settings["author"].get("script_checks", True)
    for attempt in range(1, (settings["author"]["max_attempts"] if checks else 1) + 1):
        result = rendered_call(
            config,
            unit / f"author-{attempt}",
            "writer.yaml",
            prompt + feedback,
            {"document_text": source},
            images,
            settings["author"]["runtime"],
        )
        if isinstance(result, list):  # a retry sometimes returns the bare list of tasks
            result = {"tasks": result}
        tasks = result.get("tasks")
        if (
            not isinstance(tasks, list)
            or len(tasks) > count
            or not all(isinstance(t, dict) for t in tasks)
        ):
            raise ValueError("Invalid author batch")
        if not checks:  # the simple prompt does not ask for these two fields
            listed = [t["criteria"] for t in tasks if isinstance(t.get("criteria"), list)]
            for criterion in (c for criteria in listed for c in criteria if isinstance(c, dict)):
                criterion.setdefault("kind", "explicit")
                criterion.setdefault("needs_visual", False)
        problems = validate_tasks(tasks, limits, pair.get("shape")) if checks else {}
        history.append(
            {
                "attempt": attempt,
                "tasks": len(tasks),
                "problems": problems,
                "skip_reason": result.get("skip_reason"),
            }
        )
        if not problems:
            break
        feedback = pipeline.validator_feedback(
            problems, tasks, config.get("prompts_dir", pipeline.PROMPTS)
        )
    atomic_json(unit / "attempts.json", history)
    drafts, unusable = [], []
    for number, candidate in enumerate(tasks, 1):
        try:
            row = task_row(
                {**pair, "document": document},
                candidate,
                pair["conditioned_on"],
                number,
                "sdg" if checks else "sdg-simple",  # in the task id: the two recipes share pair ids
            )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            unusable.append(
                {"task": number, "error": str(error), "problems": problems.get(number, [])}
            )
            continue
        row["source"]["sdg"] = {
            "conditioned_on": pair["conditioned_on"],
            "document_pair_id": pair["document_pair_id"],
            "deliverables": candidate.get("deliverables"),
            "validator": {
                "passed": number not in problems if checks else None,  # None: no check ran
                "problems": problems.get(number, []),
                "attempts": len(history),
            },
            "authored_shape": shape(candidate),
        }
        drafts.append(row)
    atomic_json(unit / "unusable.json", unusable)
    write_rows(unit / "drafts.jsonl", drafts)
    return drafts


def author(config):
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    pairs, started, tasks, errors = rows(config["inputs"]), time.time(), [], []
    pairs = [pair for pair in pairs if in_shard(pair["pair_id"], config.get("shard", [0, 1]))]
    if any(pair["conditioned_on"] != config["conditioned_on"] for pair in pairs):
        raise ValueError("The input pairs were assigned with other conditioning switches")

    def one(pair):
        unit = output / "units" / pair["pair_id"]
        unit.mkdir(parents=True, exist_ok=True)
        return (
            rows(unit / "drafts.jsonl")
            if (unit / "drafts.jsonl").exists()
            else draft(config, pair, unit)
        )

    with ThreadPoolExecutor(config.get("concurrency", 64)) as pool:
        futures = {pool.submit(one, pair): pair for pair in pairs}
        for future in as_completed(futures):
            try:
                tasks.extend(future.result())
            except Exception as error:  # one document's failure is recorded, not retried
                errors.append(
                    {
                        "pair_id": futures[future]["pair_id"],
                        "error": repr(error),
                        "no_answer": no_answer(error),
                    }
                )
    tasks.sort(key=lambda task: task["verifier_metadata"]["task_id"])
    write_rows(output / "drafts.jsonl", tasks)
    passes = Counter(task["source"]["sdg"]["validator"]["attempts"] for task in tasks)
    summary = {
        "conditioned_on": config["conditioned_on"],
        "pairs": len(pairs),
        "tasks": len(tasks),
        "sized": sum(bool(task["source"]["sdg"]["validator"]["passed"]) for task in tasks),
        "author_passes": dict(sorted(passes.items())),
        "errors": errors,
        "seconds": time.time() - started,
    }
    down = sum(error["no_answer"] for error in errors)
    failed = systemic(down, len(pairs)) and "Systemic author errors; see failure.json"
    return finish(output, summary, failed)


def check_evidence(config, task, document, output):
    """The source check of one task: every criterion against the pages it cites, in batches of at most 50
    pages. Page images and text come from the document manifest, and a cited page must be a physical position
    (the author is told to cite positions; printed page labels are not resolved)."""
    from .calls import reference_pages, rendered_call
    from .source_check import source_batches

    pages, _, images = inputs.document_inputs(document, Path(output) / "pages")
    template = yaml.safe_load(Path(config["source_prompt"]).read_text())["user"]
    meta = task["verifier_metadata"]
    evidence = copy.deepcopy(meta["criteria"])
    for criterion in evidence:
        found = reference_pages(criterion["evidence_pages"], len(pages))
        criterion["authored_evidence_pages"] = criterion["evidence_pages"]
        criterion["evidence_pages"] = sorted(found)
    batches = source_batches(evidence, len(pages))
    reviews = []
    for index, (subset, numbers) in enumerate(batches):
        source = "\n\n".join(
            f"Page {p['page_number']}\n{p['text']}" for p in pages if p["page_number"] in numbers
        )
        lines = "\n".join(
            f"{c['index']}. {c['criterion']} [{'kind: ' + str(c['kind']) + '; ' if c.get('kind') else ''}"
            f"visual: {c['needs_visual']}; author page references: {c['authored_evidence_pages']}; "
            f"candidate PDF positions: {c['evidence_pages']}]"
            for c in subset
        )
        text = template
        for key, value in {
            "{{EVIDENCE_PAGES}}": ", ".join(map(str, numbers)),
            "{{PAGES}}": str(len(pages)),
            "{{SOURCE_TEXT}}": source,
            "{{REQUEST}}": meta["prompt"],
            "{{CRITERIA_LINES}}": lines,
        }.items():
            text = text.replace(key, value)
        review = rendered_call(
            config,
            Path(output) / f"evidence-only-batch-{index:02d}",
            "source-check.yaml",
            text,
            {},
            [images[n - 1] for n in numbers],
        )
        if {v["n"] for v in review["criteria"]} != {c["index"] for c in subset}:
            raise ValueError("Incomplete source-check evidence batch")
        for verdict in review["criteria"]:
            if verdict["verdict"] == "correct" and not set(
                verdict.get("evidence_pages", [])
            ) <= set(numbers):
                raise ValueError("Source judgment cites evidence it did not receive")
        reviews.append(review)
    result = (
        reviews[0]
        if len(reviews) == 1
        else {
            "criteria": [v for review in reviews for v in review["criteria"]],
            "realistic": all(r.get("realistic") is True for r in reviews),
            "trick": any(r.get("trick") is not False for r in reviews),
            "batches": reviews,
        }
    )
    result = {
        **result,
        "evidence_coverage": {
            "document_pages": len(pages),
            "pages_by_batch": [numbers for _, numbers in batches],
            "policy": "cited evidence images and page text from the document manifest; no whole-document claim",
        },
    }
    result["checked_content_sha256"] = checked_content(task)
    atomic_json(Path(output) / "source-review.json", result)
    return result


def checked_content(task):
    """What a saved source review was made for: the request and the criteria as they were checked."""
    meta = task["verifier_metadata"]
    return digest({"request": meta.get("prompt"), "criteria": meta["criteria"]})


def source_check(config, task, document, output):
    """The verified task, or None when too few criteria are supported or the request is not usable."""
    from .source_check import keep_supported_criteria

    saved = Path(output) / "source-review.json"
    result = json.loads(saved.read_text()) if saved.exists() else None
    # A review is reused only for the text it was made for: a task written again under the same id is
    # checked again.
    if not result or result.get("checked_content_sha256") != checked_content(task):
        result = check_evidence(config, task, document, output)
    verdicts = {v["n"]: v for v in result["criteria"]}
    if set(verdicts) != {c["index"] for c in task["verifier_metadata"]["criteria"]}:
        raise ValueError("Incomplete source check")
    # The checker's reply is read for its verdicts and evidence pages only. A flagged criterion is dropped (or,
    # for an ambiguous implicit one, set aside as optional), so every graded criterion is the author's own text.
    return keep_supported_criteria(
        task,
        document,
        result,
        verdicts,
        saved,
        config["settings"]["verify"]["min_supported_criteria"],
    )


def verify(config):
    """Source-check the author's drafts. Writes tasks.jsonl (verified) and all-tasks.jsonl (every draft)."""
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings, started, errors = config["settings"], time.time(), []
    documents = {pair["pair_id"]: pair["document"] for pair in rows(config["inputs"])}
    if not glob.glob(str(config["drafts"])):  # the stage before this one has not written its file
        raise FileNotFoundError(f"No file matches {config['drafts']}")
    drafts = gather(config["drafts"])

    def one(task):
        if (
            settings["verify"]["only_sized"]
            and task["source"]["sdg"]["validator"]["passed"] is False
        ):
            return task
        document = documents[task["source"]["pair_id"]]
        document = {**document, "pages": task["source"]["source_pages"]}
        checked = source_check(
            config,
            task,
            document,
            output / "units" / task["source"]["pair_id"] / task["verifier_metadata"]["task_id"],
        )
        if not checked:
            return task
        meta = checked["verifier_metadata"]
        checked["source"]["sdg"]["validator_after_verify"] = validate_task(
            {"request": meta["prompt"], "criteria": meta["criteria"]},
            {**settings["validator"], "max_page_count": document["pages"]},
        )
        return checked

    results = []
    with ThreadPoolExecutor(config.get("verify_concurrency", 16)) as pool:
        futures = {pool.submit(one, task): task for task in drafts}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                task = futures[future]
                errors.append(
                    {
                        "task_id": task["verifier_metadata"]["task_id"],
                        "error": repr(error),
                        "no_answer": no_answer(error),
                    }
                )
                results.append(task)
    results.sort(key=lambda task: task["verifier_metadata"]["task_id"])
    verified = [task for task in results if task["source"].get("source_verified")]
    write_rows(output / "all-tasks.jsonl", results)
    write_rows(output / "tasks.jsonl", verified)
    summary = {
        "conditioned_on": config["conditioned_on"],
        "drafts": len(drafts),
        "verified": len(verified),
        "errors": errors,
        "criteria_dropped": sum(len(t["source"].get("dropped_criteria", [])) for t in verified),
        "seconds": time.time() - started,
    }
    unsized = settings["verify"]["only_sized"] and sum(
        task["source"]["sdg"]["validator"]["passed"] is False for task in drafts
    )
    down = sum(error["no_answer"] for error in errors)
    failed = systemic(down, len(drafts) - unsized) and "Systemic checker errors; see failure.json"
    return finish(output, summary, failed)


def grade(config):
    """Publish one grade per student answer, reusing the profile verdicts when available."""
    summary, failed = grading_summary(config)
    return finish(config["output_dir"], summary, failed)


def grading_summary(config):
    """Grade the answers of config["rollouts"] under <output_dir>/grading. Returns the summary and, when too
    many answers could not be graded, the error to end the stage with."""
    from .calls import api_config
    from .grading import run_grading

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if config.get("profile_judge"):
        from .grading import import_inline_grades

        result = import_inline_grades(config["rollouts"], output / "grading")
    else:
        result = run_grading(
            {
                **api_config(config, output / "grading", "judge"),
                "prompts": config["judge_prompts"],
                "protocol": config["settings"]["judge"]["protocol"],
                "rollouts": config["rollouts"],
                "concurrency": config.get("grade_concurrency", 128),
            }
        )
    grades = rows(output / "grading/grades.jsonl")
    summary = {
        "answers": len(grades),
        "statuses": dict(Counter(g["status"] for g in grades)),
        "grading": {k: v for k, v in (result or {}).items() if isinstance(v, int | float | str)},
    }
    if config.get("profile_judge"):
        summary["profile_judge"] = config["profile_judge"]
    failed = systemic(summary["statuses"].get("grading_incomplete", 0), len(grades))
    return summary, failed and "Systemic judge errors; inspect grading/errors.json"


def select(config):
    """The task-criteria filter and the selection."""
    if config.get("needs") and not Path(config["needs"]).exists():
        raise ValueError(
            "Rubric extension is on and the mine stages have not finished: run mine, mine_verify and "
            f"mine_grade first, or turn rubric_extension off (missing {config['needs']})"
        )
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings = config["settings"]
    tasks = gather(config["tasks"])
    if not tasks:
        raise ValueError(f"No task rows match {config['tasks']}")
    records = task_filter.collect(
        tasks, gather(config.get("teacher")), gather(config.get("student")), settings
    )
    decisions, selected, report = task_filter.select(records, settings)
    report["pool"] = config["tasks"]
    chosen = set(selected)
    write_rows(output / "decisions.jsonl", decisions)
    write_rows(
        output / "selected-tasks.jsonl",
        [t for t in tasks if t["verifier_metadata"]["task_id"] in chosen],
    )
    atomic_json(output / "yield.json", report)
    if config.get("run_dir"):  # what the run's hosted calls cost, in all and per kept task
        from . import costs

        atomic_json(output / "cost.json", costs.summarize(config["run_dir"], report["kept_tasks"]))
    finish(
        output,
        {
            "tasks": len(tasks),
            "selected": len(chosen),
            "criteria": settings["criteria"]["enabled"],
        },
    )
    return report


def check_documents(config):
    """Check every prepared document (pages, images, text coverage); writes documents-checked.jsonl."""
    documents = rows(config["documents"])
    report = [inputs.check_document(document) for document in documents]
    write_rows(Path(config["output_dir"]) / "documents-checked.jsonl", report)
    return {
        "documents": len(report),
        "pages": sum(r["pages"] for r in report),
        "text_extraction": dict(Counter(r["text_extraction"] for r in report)),
        "pages_without_text": sum(len(r["empty_text_pages"]) for r in report),
        "documents_without_any_text": sum(len(r["empty_text_pages"]) == r["pages"] for r in report),
    }


def assign(config):
    """Check the prepared documents, then draw each document's user and the value of the author prompt's slot.
    Writes the run's pairs.jsonl, one row per document. Reads the document list and the cards; calls no model."""
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings, conditioning = config["settings"], config["conditioning"]
    checked = check_documents(config)
    documents = rows(config["documents"])
    profiles, styles = (
        json.loads(Path(config[name]).read_text()) for name in ("profiles", "styles")
    )
    catalog = json.loads(Path(config["catalog"]).read_text()) if conditioning["skills"] else None
    spots = None
    if conditioning["failures"]:  # what the score stage found the student got wrong, per document
        if not Path(config["hard_spots"]).exists():
            raise ValueError(
                "Failure conditioning is on and the probe's hard spots are missing: run the probe "
                "stages (sweeps, confirm, probe, score) first, or turn conditioning.failures off"
            )
        limits = settings["slot"]["failure"]
        spots = inputs.load_hard_spots(
            [config["hard_spots"]],
            limits["max_sweeps"],
            limits["max_parts"],
            limits["wrong_value_first"],
        )
    pairs = inputs.assign(documents, profiles, styles, conditioning, settings, catalog, spots)
    write_rows(config["pairs"], pairs)
    carded = {card["domain"] for card in profiles} & {card["domain"] for card in styles}
    summary = {
        "conditioned_on": config["conditioned_on"],
        "documents": len(pairs),
        "documents_without_cards": sum(d["domain"] not in carded for d in documents),
        "documents_with_slot_content": sum(
            bool(pipeline.render_slot(p["conditioning"], files=pipeline.prompt_files(settings)))
            for p in pairs
        ),
        "document_check": checked,
    }
    if conditioning["failures"]:
        # documents not probed, or where the student missed nothing, get no task
        every = inputs.assign(documents, profiles, styles, {}, settings)
        summary["documents_without_hard_spots"] = len(every) - len(pairs)
    return finish(output, summary, not pairs and "No document got a pair; see failure.json")


def teacher(config):
    """Run the teacher on the config it expects (everything but the worker's own keys)."""
    from .teacher import AdaptiveTeacher

    return AdaptiveTeacher({k: v for k, v in config.items() if k != "operation"}).run()


OPERATIONS = {
    "assign": assign,
    "author": author,
    "verify": verify,
    "teacher": teacher,
    "grade": grade,
    "filter": select,
    "sweeps": student_probe.sweeps,
    "confirm": student_probe.confirm,
    "score": student_probe.score,
    "mine": mining.mine,
    "mine_grade": mining.mine_grade,
}


def claim_shard(output, shard):
    """A sharded stage's folders hold one split of its work. Refuse a stage folder that was written with
    another number of shards: its other folders would be read as part of this run."""
    index, count = shard
    saved = output / "shard.json"
    beyond = [
        folder.name
        for folder in output.parent.glob("shard-*")
        if folder.name.split("-")[1].isdigit() and int(folder.name.split("-")[1]) >= count
    ]
    claims = [json.loads(claim.read_text()) for claim in output.parent.glob("shard-*/shard.json")]
    other = any(claim[1] != count for claim in claims)
    if beyond or other or (saved.exists() and json.loads(saved.read_text()) != [index, count]):
        raise ValueError(
            f"{output.parent} was written with another number of shards; use a new run folder, or "
            "remove this stage's folder and those of the stages after it"
        )
    atomic_json(saved, [index, count])


def run_stage(config, name=None):
    """Run one stage of a run, once: a stage that finished is not run again, and its saved summary is
    returned. The files a later stage has already read (the tasks the student answered, the probe rows)
    therefore stay as they are when the workflow is submitted again. To redo a stage, remove its folder
    and those of the stages after it. The filter is the exception: it calls no model and no stage reads
    it, so it is computed again every time."""
    from . import costs

    output = Path(config["output_dir"])
    if "shard" in config:  # first: a finished shard is reused only under its own split
        claim_shard(output, config["shard"])
    output.mkdir(parents=True, exist_ok=True)
    done = output / "completion.json"
    if config["operation"] != "filter" and done.exists():
        saved = json.loads(done.read_text())
        if config["operation"] == "grade" and saved.get("profile_judge") != config.get(
            "profile_judge"
        ):
            raise ValueError("Profile judge changed. Use a fresh run_dir")
        return {**saved, "reused": True}
    done.unlink(missing_ok=True)  # the filter's: a failed run must not keep the previous result
    costs.install(output / "api-cost.jsonl", name or config["operation"])
    return OPERATIONS[config["operation"]](config)


def main():
    from . import layout

    parser = argparse.ArgumentParser(description="One stage of a task-generation run.")
    parser.add_argument("--operation", required=True, choices=[*OPERATIONS, "mine_verify"])
    parser.add_argument("--run", required=True, help="the workflow's `run` mapping, as JSON")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    a = parser.parse_args()
    config = layout.stage_config(a.operation, json.loads(a.run), a.shard, a.shards)
    print(json.dumps(run_stage(config, a.operation)), flush=True)


if __name__ == "__main__":
    main()
