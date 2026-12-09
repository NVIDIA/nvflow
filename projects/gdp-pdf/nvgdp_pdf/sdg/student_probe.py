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

"""Failure conditioning: find what the student gets wrong on each document before the author writes its tasks.

  sweeps    The author model writes sweep questions for a document (probe-questions.yaml: "list every ...",
            "add up all ..."), each with its parts: the reference answer. With probe.second_reading it then
            answers them again without seeing the parts.
  confirm   Writes the student's probe rows, one Gym row per sweep that has a confirmed part. Without a second
            reading every part counts as confirmed and no model is called; with one, the judge compares the
            second reading with the parts and a part both readings agree on is confirmed.
  (probe)   The student answers every row `probe.answers` times: the `probe` stage, a Gym collection.
  score     The judge scores every part of every student answer. A confirmed part the student got wrong or left
            out in at least one try is a hard spot. A document's hard spots go to the author
            (pipeline.failure_lines).

Everything is cached per document under a probe folder, so a later run that points at the same folder
skips the documents that are done:
  <probe_dir>/probe.json                                   what the sweeps depend on: prompts, author model, limits
  <probe_dir>/documents/<sha256>/sweeps.json               the sweeps and the second reading
  <probe_dir>/documents/<sha256>/confirmed.json            per sweep, which parts are confirmed
  <probe_dir>/students/<student>/student.json              the student checkpoint and the answers per sweep
  <probe_dir>/students/<student>/rows/tasks.jsonl          probe rows of the documents not scored yet
  <probe_dir>/students/<student>/documents/<sha256>/       verdicts.jsonl (one row per answer), hard.json
A folder made with other prompts, limits or another student is refused, never reused. The sweeps do not depend
on the student, so a second student under the same folder reuses them.
"""

import glob
import hashlib
import json
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from . import inputs, pipeline
from .grading import _lines
from .storage import atomic_json, digest, finish, in_shard, no_answer, rows, systemic, write_rows

ANSWERS_PROMPT = "probe-answers.yaml"
# The judge's reply, enforced by the endpoint: a verdict for every numbered part, then the result.
REPLY = {
    "type": "json_schema",
    "json_schema": {
        "name": "v",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["parts", "result", "extra_wrong_items"],
            "properties": {
                "parts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["n", "verdict", "student_says"],
                        "properties": {
                            "n": {"type": "integer"},
                            "verdict": {"type": "string", "enum": ["correct", "wrong", "missing"]},
                            "student_says": {"type": "string"},
                        },
                    },
                },
                "result": {
                    "type": "string",
                    "enum": ["correct", "wrong", "missing", "not_applicable"],
                },
                "extra_wrong_items": {"type": "integer"},
            },
        },
    },
}
# A probe row is not graded by rubric; the Gym row format needs one criterion.
ROW_CRITERION = {
    "index": 1,
    "criterion": "The response should answer the request.",
    "kind": "explicit",
    "evidence_pages": [1],
    "needs_visual": False,
}


def fill(text, **values):
    """Replace each {name} once, in one pass, so braces inside a value (JSON, a model's answer) stay as they are."""
    return re.sub(
        r"\{(" + "|".join(values) + r")\}", lambda match: str(values[match.group(1)]), text
    )


def texts(settings, prompts=pipeline.PROMPTS):
    """The probe's four prompt texts: the sweep writer, the second reading, the student's lead-in, the judge."""
    answers = yaml.safe_load((Path(prompts) / ANSWERS_PROMPT).read_text())
    return {
        "sweeps": yaml.safe_load((Path(prompts) / settings["probe"]["prompt"]).read_text())["user"],
        **{name: answers[name] for name in ("reread", "student", "judge")},
    }


def probe_skills(settings):
    """The skills a sweep can be labelled with: the fixed list without the ones a direct question cannot test."""
    return [
        skill for skill in pipeline.skills() if skill["id"] not in settings["probe"]["skip_skills"]
    ]


def student_name(model, answers):
    """The student's folder under the probe folder: the checkpoint's name and the answers per sweep."""
    return f"{Path(model).name}-k{answers}"


def identities(settings, student_model, prompts=pipeline.PROMPTS, author_model=None):
    """(what the sweeps depend on, what the student's results depend on), as saved in the probe folder.
    `author_model` is the checkpoint the job serves under the author's name, when the workflow names one."""
    probe = settings["probe"]
    sweeps = {
        "prompts_sha256": digest(texts(settings, prompts)),
        "author": author_model or settings["models"]["runtimes"]["author"]["model"],
        "sweeps": probe["sweeps"],
        "min_parts": probe["min_parts"],
        "skills": [s["id"] for s in probe_skills(settings)],
        "second_reading": probe["second_reading"],
    }
    student = {
        "student_model": student_model,
        "answers": probe["answers"],
        "probe_sha256": digest(sweeps),
        "min_tries": probe["min_tries"],
        "answer_characters": probe["answer_characters"],
    }
    return sweeps, student


def claim(path, identity):
    """Record what a cache folder was made with on first use; refuse a folder made with anything else."""
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != identity:
            changed = sorted(
                key for key in {*saved, *identity} if saved.get(key) != identity.get(key)
            )
            raise ValueError(
                f"{path} was made with another {', '.join(changed)}; point probe_dir at a new folder"
            )
    else:
        atomic_json(path, identity)


def cache(config):
    """(probe folder, the student's folder under it), with both identities checked."""
    settings, probe = config["settings"], Path(config["probe_dir"])
    sweeps, student = identities(
        settings,
        config["student_model"],
        config.get("prompts_dir", pipeline.PROMPTS),
        config.get("author_model"),
    )
    folder = (
        probe / "students" / student_name(config["student_model"], settings["probe"]["answers"])
    )
    claim(probe / "probe.json", sweeps)
    claim(folder / "student.json", student)
    return probe, folder


def documents(config):
    """The run's documents within the page limit: the pool every run draws from."""
    limit = config["settings"]["documents"].get("max_pages")
    return [d for d in rows(config["documents"]) if not limit or d["pages"] <= limit]


def sweep_prompt(document, pages, settings, prompts=pipeline.PROMPTS):
    count = next(
        sweeps for limit, sweeps in settings["probe"]["sweeps"] if limit is None or pages <= limit
    )
    return fill(
        texts(settings, prompts)["sweeps"],
        domain=document["domain"],
        document_type=str(document.get("document_type") or "document").replace("_", " "),
        pages=f"{pages} page{'' if pages == 1 else 's'}",
        count=count,
        skills="\n".join(
            f"  - {skill['id']}: {skill['name']}." for skill in probe_skills(settings)
        ),
    )


def usable_sweeps(found, settings):
    """The sweeps worth asking: a question, enough parts (objects), listed pages, a skill from the list."""
    allowed = {skill["id"] for skill in probe_skills(settings)}
    return [
        q
        for q in found or []
        if isinstance(q, dict)
        and q.get("question")
        and q.get("skill") in allowed
        and len(q.get("parts") or []) >= settings["probe"]["min_parts"]
        and all(isinstance(part, dict) for part in q["parts"])
        and isinstance(q.get("pages"), list)
    ]


def judge_prompt(question, answer, settings, prompts=pipeline.PROMPTS):
    parts = "\n".join(
        f"{n}. {part.get('item')}: {part.get('value')}"
        for n, part in enumerate(question["parts"], 1)
    )
    return fill(
        texts(settings, prompts)["judge"],
        request=question["question"],
        parts=parts,
        result=question.get("result") if question.get("result") is not None else "(none)",
        answer=str(answer)[: settings["probe"]["answer_characters"]],
    )


def judge_parts(config, unit, question, answer):
    """the judge's verdict on every part of one answer. A failed or unusable call is an error verdict: the answer
    then confirms nothing and counts as no try, and the saved call says what went wrong."""
    from .calls import rendered_call

    try:
        reply = rendered_call(
            config,
            unit,
            "judge.yaml",
            judge_prompt(
                question, answer, config["settings"], config.get("prompts_dir", pipeline.PROMPTS)
            ),
            {},
            (),
            "judge_parts",
        )
        return {
            "parts": reply["parts"],
            "result": reply["result"],
            "extra_wrong_items": reply["extra_wrong_items"],
        }
    except Exception as error:
        return {
            "parts": [],
            "result": "error",
            "extra_wrong_items": 0,
            "error": repr(error)[:300],
            "no_answer": no_answer(error),
        }


def with_reply_format(config):
    """The worker config with the judge's reply format added to its sampling (too long for the settings file)."""
    sampling = {
        **config["sampling"],
        "judge_parts": {**config["sampling"]["judge_parts"], "response_format": REPLY},
    }
    return {**config, "sampling": sampling}


def write_sweeps(config, document, unit):
    """One document's sweeps and the second reading -> sweeps.json."""
    from .calls import rendered_call

    settings, prompts = config["settings"], config.get("prompts_dir", pipeline.PROMPTS)
    pages, source, images = inputs.document_inputs(document, unit / "pages")
    found = rendered_call(
        config,
        unit / "write",
        "sweeps.yaml",
        sweep_prompt(document, len(pages), settings, prompts),
        {"document_text": source},
        images,
        "author",
    )
    questions, reread = usable_sweeps(found.get("questions"), settings), {}
    if questions and settings["probe"]["second_reading"]:
        numbered = "\n\n".join(f"{n}. {q['question']}" for n, q in enumerate(questions, 1))
        again = rendered_call(
            config,
            unit / "reread",
            "reread.yaml",
            fill(texts(settings, prompts)["reread"], questions=numbered),
            {"document_text": source},
            images,
            "author",
        )
        reread = {
            str(int(a["n"])): a["answer"]
            if isinstance(a.get("answer"), str)
            else json.dumps(a.get("answer"), ensure_ascii=False)
            for a in again.get("answers") or []
            if isinstance(a, dict) and "n" in a
        }
    saved = {
        "document": {
            "sha256": document["sha256"],
            "domain": document["domain"],
            "document_type": document.get("document_type"),
            "pages": len(pages),
        },
        "questions": questions,
        "reread": reread,
    }
    atomic_json(unit / "sweeps.json", saved)
    return saved


def sweeps(config):
    """Write the sweeps of every document that has none in the probe folder. Runs beside the author-model server."""
    probe, _ = cache(config)
    started, errors = time.time(), []
    shard = config.get("shard", [0, 1])
    # A document the run cannot use (a page image missing) stops the run here, before the student is
    # probed, and not at the assign stage after it.
    for document in rows(config["documents"]):
        if in_shard(document["sha256"], shard):
            inputs.check_document(document)
    todo = [d for d in documents(config) if in_shard(d["sha256"], shard)]
    new = [d for d in todo if not (probe / "documents" / d["sha256"] / "sweeps.json").exists()]

    def one(document):
        unit = probe / "documents" / document["sha256"]
        unit.mkdir(parents=True, exist_ok=True)
        try:
            return write_sweeps(config, document, unit)
        except Exception as error:  # one document's failure is recorded, not retried
            errors.append(
                {"sha256": document["sha256"], "error": repr(error), "no_answer": no_answer(error)}
            )

    with ThreadPoolExecutor(config.get("concurrency", 64)) as pool:
        written = [saved for saved in pool.map(one, new) if saved]
    summary = {
        "documents": len(todo),
        "already_done": len(todo) - len(new),
        "written": len(written),
        "sweeps": sum(len(s["questions"]) for s in written),
        "parts": sum(len(q["parts"]) for s in written for q in s["questions"]),
        "need_image": sum(bool(q.get("needs_image")) for s in written for q in s["questions"]),
        "errors": errors,
        "seconds": time.time() - started,
    }
    down = sum(error["no_answer"] for error in errors)
    failed = systemic(down, len(new)) and "Systemic sweep errors; see failure.json"
    return finish(config["output_dir"], summary, failed)


def probe_rows(units, lead):
    """Gym rows that put every sweep with a confirmed part to the student, shortest documents first.

    `units` are (document row, saved sweeps, confirmed) triples; `lead` is the sentence before each sweep. Task ids
    are probe-<sha's first 10>-<sweep number>.
    """
    found = []
    for document, saved, confirmed in units:
        sha = document["sha256"]
        for number, question in enumerate(saved["questions"], 1):
            if not any(confirmed.get(str(number), [])):
                continue
            text = lead + question["question"]
            found.append(
                (
                    saved["document"]["pages"],
                    {
                        "document_id": sha,
                        "responses_create_params": {
                            "input": [
                                {"role": "user", "content": [{"type": "input_text", "text": text}]}
                            ]
                        },
                        "verifier_metadata": {
                            "task_id": f"probe-{sha[:10]}-{number}",
                            "domain": saved["document"]["domain"],
                            "prompt": text,
                            "criteria": [ROW_CRITERION],
                            "document_manifest": document["document_manifest"],
                            "source_pdf": document["pdf"],
                        },
                        "source": {
                            "recipe": "sdg-probe",
                            "source_pages": saved["document"]["pages"],
                            "source_verified": False,
                        },
                    },
                )
            )
    found.sort(
        key=lambda item: (
            item[0],
            hashlib.sha256(item[1]["verifier_metadata"]["task_id"].encode()).hexdigest(),
        )
    )
    return [row for _, row in found]


def confirm(config):
    """Confirm the parts of every document's sweeps, then write the probe rows of the documents the student has
    not been scored on. Hosted calls only."""
    probe, folder = cache(config)
    config, started = with_reply_format(config), time.time()
    lead = texts(config["settings"], config.get("prompts_dir", pipeline.PROMPTS))["student"]
    have = {
        d["sha256"]: d
        for d in documents(config)
        if (probe / "documents" / d["sha256"] / "sweeps.json").exists()
    }
    saved = {
        sha: json.loads((probe / "documents" / sha / "sweeps.json").read_text()) for sha in have
    }
    new = [sha for sha in have if not (probe / "documents" / sha / "confirmed.json").exists()]

    def one(job):
        sha, number, question = job
        answer = saved[sha]["reread"].get(str(number), "")
        if not answer.strip():  # the author model gave no second reading: nothing is confirmed
            return job, set()
        verdict = judge_parts(
            config, probe / "documents" / sha / "confirm" / f"{number:02d}", question, answer
        )
        if verdict["result"] == "error":  # the document stays unconfirmed, for the rerun
            errors.append(sha)
            down.append(verdict["no_answer"])
        return job, {part["n"] for part in verdict["parts"] if part["verdict"] == "correct"}

    jobs = [
        (sha, number, question)
        for sha in new
        for number, question in enumerate(saved[sha]["questions"], 1)
    ]
    agreed, errors, down = defaultdict(dict), [], []
    if not config["settings"]["probe"]["second_reading"]:
        # No second reading: the parts written with the sweep are the reference, and no model is called here.
        for sha, number, question in jobs:
            agreed[sha][str(number)] = [True] * len(question["parts"])
        jobs = []
    with ThreadPoolExecutor(config.get("concurrency", 64)) as pool:
        for (sha, number, question), correct in pool.map(one, jobs):
            agreed[sha][str(number)] = [n in correct for n in range(1, len(question["parts"]) + 1)]
    for sha in set(new) - set(errors):
        atomic_json(probe / "documents" / sha / "confirmed.json", agreed[sha])
    have = {sha: document for sha, document in have.items() if sha not in errors}
    confirmed = {
        sha: json.loads((probe / "documents" / sha / "confirmed.json").read_text()) for sha in have
    }
    waiting = [sha for sha in have if not (folder / "documents" / sha / "hard.json").exists()]
    found = probe_rows([(have[sha], saved[sha], confirmed[sha]) for sha in waiting], lead)
    # The probe stage's input: every row in one file (the collection splits it into chunks itself).
    write_rows(Path(config["output_dir"]) / "rows.jsonl", found)
    write_rows(folder / "rows/tasks.jsonl", found)
    parts = [flag for sha in have for flags in confirmed[sha].values() for flag in flags]
    summary = {
        "documents_with_sweeps": len(have),
        "newly_confirmed": len(new),
        "judge_errors": len(errors),
        "parts": len(parts),
        "confirmed_parts": sum(parts),
        "documents_already_scored": len(have) - len(waiting),
        "documents_to_probe": len({row["document_id"] for row in found}),
        "rows": [len(found)],
        "student": folder.name,
        "seconds": time.time() - started,
    }
    failed = systemic(sum(down), len(jobs)) and "Systemic judge errors; see failure.json"
    return finish(config["output_dir"], summary, failed)


def answer_text(rollout):
    """The student's final answer in one Gym rollout row (empty when it produced none)."""
    output = (rollout.get("response") or {}).get("output") or []
    return "\n".join(
        part.get("text", "")
        for item in output
        if item.get("type") == "message"
        for part in item.get("content") or []
        if isinstance(part, dict)
    )


def hard_spots(saved, confirmed, verdicts, min_tries=2):
    """(hard spots, counts) of one document from the scored student answers.

    `verdicts` maps a sweep number to its verdict rows (one per student answer). Empty answers and judge errors are
    not tries. A sweep, and a part, counts only with at least min_tries tries; a part counts only if confirmed.
    A hard spot is a sweep with the parts the student got wrong or left out in at least one try.
    """
    spots, counts = [], Counter()
    for number, question in enumerate(saved["questions"], 1):
        tries = [
            row
            for row in verdicts.get(number, [])
            if row.get("result") != "error" and not row.get("empty")
        ]
        flags = confirmed.get(str(number), [])
        if len(tries) < min_tries:
            continue
        parts = []
        for n, part in enumerate(question["parts"], 1):
            if n > len(flags) or not flags[n - 1]:
                counts["unconfirmed"] += 1
                continue
            seen = [next((p for p in row["parts"] if p["n"] == n), None) for row in tries]
            seen = [p for p in seen if p]
            if len(seen) < min_tries:
                continue
            bad = [p for p in seen if p["verdict"] != "correct"]
            counts["parts"] += 1
            counts["parts", question["skill"]] += 1
            if not bad:
                continue
            counts["always" if len(bad) == len(seen) else "sometimes"] += 1
            counts["missed", question["skill"]] += 1
            said = sorted(
                {p["student_says"] for p in bad if p["verdict"] == "wrong" and p["student_says"]}
            )
            parts.append(
                {
                    "item": part.get("item"),
                    "right": part.get("value"),
                    "said": said[:2],
                    "wrong_tries": len(bad),
                    "tries": len(seen),
                    "left_out": sum(p["verdict"] == "missing" for p in bad),
                }
            )
        if parts:
            spots.append(
                {
                    "skill": question["skill"],
                    "question": question["question"],
                    "pages": question.get("pages"),
                    "needs_image": bool(question.get("needs_image")),
                    "parts": parts,
                }
            )
    return spots, counts


def score(config):
    """Score the student's answers to the probe rows part by part and write each probed document's hard spots,
    then hard-spots.jsonl for the run's documents (read by the assign stage). Hosted calls only."""
    probe, folder = cache(config)
    config, started, settings = with_reply_format(config), time.time(), config["settings"]
    asked = {
        row["verifier_metadata"]["task_id"]: row["document_id"]
        for path in sorted((folder / "rows").glob("tasks*.jsonl"))
        for row in rows(path)
    }
    answers = {
        (r["verifier_metadata"]["task_id"], r["_ng_rollout_index"]): answer_text(r)
        for path in sorted(glob.glob(config["rollouts"]))
        for r in rows(path)
        if r["verifier_metadata"]["task_id"] in asked
    }
    missing = len(asked) * settings["probe"]["answers"] - len(answers)
    if (
        asked
        and missing
        > settings["probe"]["max_missing_answers"] * len(asked) * settings["probe"]["answers"]
    ):
        raise RuntimeError(
            f"{missing} of the student's {len(asked) * settings['probe']['answers']} answers are missing; "
            "finish the probe stage before scoring"
        )
    # A document none of whose answers arrived stays unscored, so the next probe asks it again.
    probed = sorted({asked[task_id] for task_id, _ in answers})
    saved = {
        sha: json.loads((probe / "documents" / sha / "sweeps.json").read_text()) for sha in probed
    }
    verdicts, lock = defaultdict(list), threading.Lock()
    for sha in probed:
        # A call without an answer is not final: it is judged again, and an answer's newest row stands.
        found = map(json.loads, _lines(folder / "documents" / sha / "verdicts.jsonl"))
        newest = {(row["task_id"], row["attempt"]): row for row in found}
        verdicts[sha] = [row for row in newest.values() if not row.get("no_answer")]
    done = {(row["task_id"], row["attempt"]) for found in verdicts.values() for row in found}

    def one(job):
        (task_id, attempt), answer = job
        sha, number = asked[task_id], int(task_id.rsplit("-", 1)[1])
        question = saved[sha]["questions"][number - 1]
        if answer.strip():
            verdict = judge_parts(
                config,
                folder / "documents" / sha / "judge" / f"{number:02d}-{attempt}",
                question,
                answer,
            )
        else:  # no answer: every part is missing, and no call is made
            verdict = {
                "parts": [
                    {"n": n, "verdict": "missing", "student_says": ""}
                    for n in range(1, len(question["parts"]) + 1)
                ],
                "result": "missing",
                "extra_wrong_items": 0,
            }
        row = {"task_id": task_id, "attempt": attempt, "empty": not answer.strip(), **verdict}
        with lock:
            (folder / "documents" / sha).mkdir(parents=True, exist_ok=True)
            with (folder / "documents" / sha / "verdicts.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            verdicts[sha].append(row)

    with ThreadPoolExecutor(config.get("concurrency", 64)) as pool:
        list(pool.map(one, sorted(job for job in answers.items() if job[0] not in done)))
    counts, output = Counter(), Path(config["output_dir"])
    errors = sum(row.get("no_answer", False) for found in verdicts.values() for row in found)
    if systemic(errors, len(answers)):  # no hard.json from a judge that was down
        finish(output, {"judge_errors": errors}, "Systemic judge errors; see failure.json")
    for sha in probed:
        by_sweep = defaultdict(list)
        for row in verdicts[sha]:
            by_sweep[int(row["task_id"].rsplit("-", 1)[1])].append(row)
        confirmed = json.loads((probe / "documents" / sha / "confirmed.json").read_text())
        spots, found = hard_spots(saved[sha], confirmed, by_sweep, settings["probe"]["min_tries"])
        counts.update(found)
        atomic_json(folder / "documents" / sha / "hard.json", spots)
    listed = [
        {
            "sha256": d["sha256"],
            "spots": json.loads((folder / "documents" / d["sha256"] / "hard.json").read_text()),
        }
        for d in documents(config)
        if (folder / "documents" / d["sha256"] / "hard.json").exists()
    ]
    write_rows(output / "hard-spots.jsonl", listed)
    skills = sorted({key[1] for key in counts if isinstance(key, tuple)})
    summary = {
        "student": folder.name,
        "documents_scored_now": len(probed),
        "documents_without_answers": len(set(asked.values())) - len(probed),
        "answers": len(answers),
        "answers_missing": missing,
        "judge_errors": errors,
        "confirmed_parts_scored": counts["parts"],
        "unconfirmed_parts": counts["unconfirmed"],
        "always_wrong": counts["always"],
        "sometimes_wrong": counts["sometimes"],
        "share_with_any_miss": round(
            (counts["always"] + counts["sometimes"]) / max(counts["parts"], 1), 3
        ),
        "missed_by_skill": {
            skill: f"{counts['missed', skill]}/{counts['parts', skill]}" for skill in skills
        },
        "documents_listed": len(listed),
        "documents_with_hard_spots": sum(bool(row["spots"]) for row in listed),
        "seconds": time.time() - started,
    }
    return finish(output, summary)
