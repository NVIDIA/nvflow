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

"""Grade saved answers one rubric criterion at a time, with the GDP.pdf evaluation's judge prompt.

Records are kept in three append-only files per grading folder:

  units.jsonl   one line per graded criterion: task_attempt, criterion_index, input, grade
  calls.jsonl   one line per judge call (with task_attempt and criterion_index) and per
                transport event (stream progress, failed request; linked by request_id)
  cache.jsonl   one line per saved judge response, keyed by request_id

A rerun reads them back, so a criterion that was graded is never sent to the judge again.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from .storage import atomic_json

UNITS, CALLS, CACHE = "units.jsonl", "calls.jsonl", "cache.jsonl"


def _lines(path):
    """Complete lines of an append-only file; a line torn by a crash is cut off first."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
        with path.open("r+b") as stream:
            stream.truncate(keep)
        data = data[:keep]
    return [line for line in data.decode().split("\n") if line.strip()]


class _Appender:
    """Thread-safe line appender with the write/flush interface ModelClient expects."""

    def __init__(self, path):
        self.path, self.lock, self.stream = Path(path), threading.Lock(), None

    def write(self, text):
        with self.lock:
            if self.stream is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.stream = self.path.open("a")
            self.stream.write(text)
            self.stream.flush()

    def flush(self):
        pass

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None


class GradingStore:
    """Saved grades and judge responses of one grading folder."""

    def __init__(self, output):
        self.output = Path(output)
        self.lock = threading.Lock()
        self.grades, self.responses = {}, {}
        for line in _lines(self.output / UNITS):
            unit = json.loads(line)
            if unit.get("grade") is not None:
                self.grades[unit["task_attempt"], unit["criterion_index"]] = unit["grade"]
        for line in _lines(self.output / CACHE):
            saved = json.loads(line)
            self.responses[saved["request_id"]] = saved
        self.units = _Appender(self.output / UNITS)
        self.calls = _Appender(self.output / CALLS)
        self.cache = _Appender(self.output / CACHE)

    def grade(self, key, index):
        return self.grades.get((key, index))

    def record(self, key, index, data, grade):
        self.units.write(
            json.dumps(
                {"task_attempt": key, "criterion_index": index, "input": data, "grade": grade},
                ensure_ascii=False,
            )
            + "\n"
        )
        with self.lock:
            self.grades[key, index] = grade

    # Response cache interface used by ModelClient.
    def load(self, request_id):
        with self.lock:
            return self.responses.get(request_id)

    def save(self, request_id, saved):
        self.cache.write(json.dumps(saved, ensure_ascii=False) + "\n")
        with self.lock:
            self.responses[request_id] = saved

    def close(self):
        for stream in (self.units, self.calls, self.cache):
            stream.close()


JUDGE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "individual_criteria_score",
        "strict": True,
        "schema": {
            "type": "object",
            "required": ["rationale", "score"],
            "additionalProperties": False,
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": "Text describing the evaluation criterion",
                },
                "score": {
                    "type": "string",
                    "enum": ["0", "1"],
                    "description": "Score value: '0' (does not satisfy) or '1' (perfectly satisfies)",
                },
            },
        },
    },
}


def _attempt(row: dict) -> dict:
    from .client import final_text
    from .storage import digest

    meta = row["verifier_metadata"]
    answer = final_text(row)
    return {
        "task_id": meta["task_id"],
        "attempt_id": row["_ng_rollout_index"],
        "rollout_sha256": digest(row),
        "status": "completed" if answer else "incomplete",
        "final": answer,
        "evaluations": [],
        "num_criteria": len(meta["criteria"]),
    }


def _finish_attempt(result: dict) -> None:
    ev = sorted(result["evaluations"], key=lambda v: v["index"])
    result["evaluations"] = ev
    if result["status"] == "completed":
        if not ev or len(ev) != result["num_criteria"]:
            result["status"] = "grading_incomplete"
            return
        result["passed"] = [v["passed"] for v in ev]
        result["mean"] = sum(result["passed"]) / len(ev)
        result["strict"] = all(result["passed"])


def _inline_checks(row: dict, rollout_hash: str) -> list[dict]:
    """Gym returns one evaluation per criterion in rubric order, including the criterion text."""
    criteria = row["verifier_metadata"]["criteria"]
    checks = row.get("criterion_evaluations") or []
    if not criteria or not isinstance(checks, list) or len(checks) != len(criteria):
        raise ValueError("Missing or partial rubric verdicts")
    result = []
    for index, (criterion, check) in enumerate(zip(criteria, checks, strict=True), 1):
        if (
            not isinstance(check, dict)
            or check.get("index") != index
            or criterion["index"] != index
            or check.get("criterion") != criterion["criterion"]
            or not isinstance(check.get("passed"), bool)
            or check.get("score") is None
            or not isinstance(check.get("response") or {}, dict)
        ):
            raise ValueError(f"Invalid or mismatched verdict for criterion {index}")
        result.append(
            {
                "index": index,
                "passed": check["passed"],
                "reason": check.get("rationale"),
                "request_id": (check.get("response") or {}).get("id"),
                "rollout_sha256": rollout_hash,
            }
        )
    return result


def import_inline_grades(rollouts: str, output: Path) -> dict:
    """Read completed Gym attempts once. Historical retries in the failures sidecar are not answers."""
    from .storage import write_rows

    output.mkdir(parents=True, exist_ok=True)
    attempts, errors = {}, []
    # Judge responses include the full prompt per criterion. Keep only compact grades in memory.
    with Path(rollouts).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            attempt = _attempt(row)
            key = f"{attempt['task_id']}-{attempt['attempt_id']}"
            if key in attempts:
                raise ValueError("Duplicate task/attempt in grading input")
            if row.get("verification_skipped"):
                raise ValueError(
                    "Expected inline verdicts. Enable verification and use a fresh run_dir"
                )
            attempts[key] = attempt
            try:
                if row.get("mask_sample") or (row.get("instance_config") or {}).get("mask_sample"):
                    raise ValueError("Masked Gym attempt")
                if attempt["status"] == "completed":
                    attempt["evaluations"] = _inline_checks(row, attempt["rollout_sha256"])
            except ValueError as exc:
                attempt["status"] = "grading_incomplete"
                errors.append({"task_attempt": key, "reason": str(exc)})
            _finish_attempt(attempt)
    write_rows(output / "grades.jsonl", list(attempts.values()))
    atomic_json(output / "errors.json", errors)
    return {"attempts": len(attempts), "criterion_calls": 0, "errors": len(errors)}


def run_grading(config, *, executor=None):
    """Grade every answer of `config["rollouts"]` against its task's criteria. One judge call per criterion,
    one pool for all of them; a call that still fails is reported in errors.json.

    The judge call is the evaluation's: the template `judge.txt` under `config["prompts"]`, a structured
    score, and a pass at a score of 1. Writes grades.jsonl (one row per answer) and errors.json.
    """
    from .client import make_client, parse_json
    from .storage import rows, write_rows

    # As calls.call: transport failures get `transport_attempts` HTTP attempts; a scored answer is final.
    runtime = dict(config["runtime"], max_attempts=config["runtime"].get("transport_attempts", 1))
    if config.get("protocol", "gym-judge") != "gym-judge":
        raise ValueError("The only judge protocol is gym-judge")
    judge_template = (Path(config["prompts"]) / "judge.txt").read_text()
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    attempts, jobs, errors = {}, [], []
    for row in rows(config["rollouts"]):
        meta = row["verifier_metadata"]
        key = f"{meta['task_id']}-{row['_ng_rollout_index']}"
        if key in attempts:
            raise ValueError("Duplicate task/attempt in grading input")
        attempt = attempts[key] = _attempt(row)
        answer = attempt["final"]
        if answer:
            jobs.extend(
                (key, i, c, meta["prompt"], answer, attempt["rollout_sha256"])
                for i, c in enumerate(meta["criteria"])
            )

    store = GradingStore(output)
    sampling = {**config["sampling"], "response_format": JUDGE_FORMAT}

    def one(job):
        key, i, criterion, question, answer, rollout_hash = job
        result = store.grade(key, i + 1)
        if result is not None:
            if result["rollout_sha256"] != rollout_hash:
                raise ValueError("Rollout changed after grading")
            return key, result
        text = criterion["criterion"].strip()
        data = {"task": question, "answer": answer, "criterion": text}
        substitutions = {
            "{{JUDGE_PROMPT}}": judge_template.format(
                response=answer, criterion=text, task_prompt=question
            )
        }
        client = make_client(runtime, config["prompts"], store.calls, store)
        try:
            reply = client.complete(
                "grade.yaml",
                substitutions,
                sampling,
                {"task_attempt": key, "criterion_index": i + 1},
            )
        finally:
            client.close()
        parsed = parse_json(reply["content"])
        score = Decimal(str(parsed["score"]).strip())
        result = {
            "index": i + 1,
            "passed": score.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP) >= 1,
            "reason": parsed.get("rationale"),
            "request_id": reply["request_id"],
            "rollout_sha256": rollout_hash,
        }
        store.record(key, i + 1, data, result)
        return key, result

    with (
        nullcontext(executor)
        if executor is not None
        else ThreadPoolExecutor(max_workers=config["concurrency"])
    ) as pool:
        pending = {pool.submit(one, j): j for j in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                key, result = future.result()
                attempts[key]["evaluations"].append(result)
            except Exception as error:
                errors.append(
                    {
                        "task_attempt": job[0],
                        "criterion_index": job[1] + 1,
                        "error_type": type(error).__name__,
                        "reason": str(error),
                    }
                )
    for result in attempts.values():
        _finish_attempt(result)
    store.close()
    write_rows(output / "grades.jsonl", list(attempts.values()))
    atomic_json(output / "errors.json", errors)
    return {"attempts": len(attempts), "criterion_calls": len(jobs), "errors": len(errors)}
