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

"""The teacher: up to three independent answers per task, each graded as it finishes; the first answer at or
above the minimum score is kept as the task's target answer.

The teacher sees what the student sees at evaluation time: the prompt of NeMo Gym's GDP.pdf agent (the
question, the extracted page text and every page image). Answers are never rewritten and the teacher gets no
feedback between attempts.
"""

import copy
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .client import ModelClient, final_text
from .grading import run_grading
from .storage import atomic_json, digest, file_hash, finish, rows, systemic, write_rows


def public_input(task):
    """One user message for the task, built by NeMo Gym's GDP.pdf agent, and the page count. Page images are
    passed as file URLs, which the model server reads from the shared mount."""
    from responses_api_agents.gdp_pdf_agent.app import (
        _build_task_text_block,
        _load_manifest,
        _manifest_text_blocks,
        _prompt_blocks,
    )

    path = Path(task["verifier_metadata"]["document_manifest"])
    document = _load_manifest(path)
    if document.get("source_dpi", document.get("image_dpi")) != 150:
        raise ValueError(f"Document is not prepared at 150 DPI: {path}")
    text, omitted = _manifest_text_blocks(document, max_pages=None)
    if omitted:
        raise ValueError(f"Page text was omitted from the prompt: {path}")
    content = []
    for page in document["pages"]:
        image = (path.parent / page["image"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(str(image))
        content.append(
            {"type": "image_url", "image_url": {"url": image.as_uri(), "detail": "high"}}
        )
    content.append(
        {"type": "text", "text": _build_task_text_block(_prompt_blocks(task), [], text)["text"]}
    )
    return {"role": "user", "content": content}, len(document["pages"])


def accepted(row, grade, minimum):
    """Whether a graded answer counts as solved: complete, every criterion graded, score at or above `minimum`."""
    checks = grade.get("evaluations", [])
    count = len(row["verifier_metadata"]["criteria"])
    return (
        bool(final_text(row))
        and grade.get("status") == "completed"
        and count > 0
        and len(checks) == count
        and grade.get("num_criteria") == count
        and {check["index"] for check in checks} == set(range(1, count + 1))
        and all(type(check.get("passed")) is bool for check in checks)
        and sum(check["passed"] for check in checks) / count >= minimum
    )


def native_response(task, attempt, reply, request, page_count):
    """A chat completion as a rollout row in NeMo Gym's Responses format."""
    choice = reply["choices"][0]
    message = choice["message"]
    reason = message.get("reasoning_content") or message.get("reasoning") or ""
    answer = message.get("content") or ""
    output = []
    if reason:
        output.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": reason}]})
    if answer:
        output.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": answer}],
            }
        )
    usage = reply.get("usage") or {}
    content = [
        (
            {"type": "input_text", "text": block["text"]}
            if block["type"] == "text"
            else {"type": "input_image", "image_url": block["image_url"]["url"], "detail": "high"}
        )
        for block in request["messages"][0]["content"]
    ]
    sampling = {key: request[key] for key in ("temperature", "top_p") if key in request}
    if "max_tokens" in request:
        sampling["max_output_tokens"] = request["max_tokens"]
    return {
        **copy.deepcopy(task),
        "_ng_rollout_index": attempt,
        "responses_create_params": {"input": [{"role": "user", "content": content}], **sampling},
        "response": {
            "model": reply.get("model"),
            "status": "completed" if choice["finish_reason"] == "stop" else "incomplete",
            "output": output,
            "usage": {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
        },
        "document_delivery": {
            "image_dpi": 150,
            "pages_per_image": 1,
            "image_type": "png",
            "image_count": page_count,
            "page_count": page_count,
        },
    }


class AdaptiveTeacher:
    policy = "First acceptable original answer; no feedback and no rewrite."

    def __init__(self, config):
        self.c = config
        self.root = Path(config["output_dir"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.tasks = rows(config["tasks"])
        self.maximum = config.get("max_attempts", 3)
        self.minimum = config.get("minimum_score", 0.8)
        if not 1 <= self.maximum <= 3 or not 0 <= self.minimum <= 1:
            raise ValueError("Expected at most three attempts and a rubric threshold in [0,1]")
        self.by_id = {t["verifier_metadata"]["task_id"]: t for t in self.tasks}
        if len(self.by_id) != len(self.tasks) or not all(
            t["source"]["source_verified"] for t in self.tasks
        ):
            raise ValueError("Expected unique source-verified tasks")
        self.model_slots = threading.Semaphore(config.get("concurrency", 16))
        identity = {"config": config, "tasks_sha256": file_hash(config["tasks"])}
        saved = self.root / "identity.json"
        if saved.exists() and json.loads(saved.read_text()) != identity:
            raise ValueError("Adaptive teacher configuration changed")
        atomic_json(saved, identity)

    def unit(self, tid, attempt):
        return self.root / "attempts" / digest(tid)[:24] / str(attempt)

    def request(self, task, attempt, unit):
        message, pages = public_input(task)
        payload = {"model": self.c["runtime"]["model"], "messages": [message], **self.c["sampling"]}
        return payload, pages

    def decode(self, task, attempt, reply, request, pages, unit):
        return native_response(task, attempt, reply, request, pages)

    def accept(self, row, grade):
        return accepted(row, grade, self.minimum)

    def selected_task(self, row):
        return self.by_id[row["verifier_metadata"]["task_id"]]

    def generate(self, task, attempt, unit):
        payload, pages = self.request(task, attempt, unit)
        runtime = {
            **self.c["runtime"],
            "api_base": os.path.expandvars(self.c["runtime"]["api_base"]),
        }
        atomic_json(unit / "request.json", payload)
        saved = unit / "response.json"
        if saved.exists():  # an answer that came back is never requested twice
            return self.decode(task, attempt, json.loads(saved.read_text()), payload, pages, unit)
        with (unit / "transport.jsonl").open("a") as log:
            client = ModelClient(runtime, self.c["grade"]["prompts"], log, None)
            try:
                reply, seconds = client.post(
                    payload, digest([task["verifier_metadata"]["task_id"], attempt])
                )
            finally:
                client.close()
        atomic_json(saved, reply)
        atomic_json(unit / "timing.json", {"seconds": seconds, "usage": reply.get("usage")})
        return self.decode(task, attempt, reply, payload, pages, unit)

    def grade(self, row, unit, pool):
        path = unit / "rollouts.jsonl"
        write_rows(path, [row])
        config = {**self.c["grade"], "output_dir": str(unit / "grading"), "rollouts": str(path)}
        run_grading(config, executor=pool)
        result = rows(unit / "grading/grades.jsonl")[0]
        if result["status"] != "grading_incomplete":  # else graded again on the rerun
            atomic_json(unit / "grade.json", result)
        return result

    def one(self, task, grade_pool):
        tid = task["verifier_metadata"]["task_id"]
        state = self.root / "tasks" / (digest(tid)[:24] + ".json")
        if state.exists():
            return json.loads(state.read_text())
        outcomes = []
        result = {
            "task_id": tid,
            "status": "exhausted",
            "selected_attempt": None,
            "attempts": outcomes,
        }
        for attempt in range(self.maximum):
            unit = self.unit(tid, attempt)
            unit.mkdir(parents=True, exist_ok=True)
            try:
                target = unit / "rollout.json"
                if target.exists():
                    row = json.loads(target.read_text())
                else:  # also a request its job cut off: started.json and no answer
                    with self.model_slots:
                        atomic_json(
                            unit / "started.json", {"time": time.time(), "attempt": attempt}
                        )
                        row = self.generate(task, attempt, unit)
                        atomic_json(target, row)
                grade_file = unit / "grade.json"
                grade = (
                    json.loads(grade_file.read_text())
                    if grade_file.exists()
                    else self.grade(row, unit, grade_pool)
                )
                if grade["rollout_sha256"] != digest(row):
                    raise ValueError("Answer changed after grading")
                outcomes.append(
                    {
                        "attempt": attempt,
                        "score": grade.get("mean"),
                        "grade_status": grade["status"],
                        "response_status": row["response"]["status"],
                        "rollout": str(target),
                        "grade": str(grade_file),
                    }
                )
                if self.accept(row, grade):
                    result.update(
                        status="accepted",
                        selected_attempt=attempt,
                        score=grade["mean"],
                        selected_rollout=str(target),
                    )
                    break
                if grade["status"] == "grading_incomplete":
                    result.update(status="grading_error")
                    break
            except Exception as exc:
                atomic_json(unit / "error.json", {"error": repr(exc)})
                result.update(status="error", error=repr(exc))
                break
        result["skipped_after_acceptance"] = (
            sum(
                not (self.unit(tid, i) / "started.json").exists()
                and not (self.unit(tid, i) / "rollout.json").exists()
                for i in range(self.maximum)
            )
            if result["status"] == "accepted"
            else 0
        )
        if not result["status"].endswith("error"):  # a failed call is tried again on the rerun
            atomic_json(state, result)
        return result

    def summary(self, results):
        return {
            "tasks": len(self.tasks),
            "finished_tasks": len(results),
            "dispositions": dict(Counter(r["status"] for r in results)),
            "accepted_tasks": sum(r["status"] == "accepted" for r in results),
            "perfect_tasks": sum(r.get("score") == 1 for r in results),
            "graded_attempts": sum(len(r["attempts"]) for r in results),
            "avoided_attempts": sum(r.get("skipped_after_acceptance", 0) for r in results),
            "maximum_attempts": self.maximum,
            "minimum_score": self.minimum,
            "policy": self.policy,
        }

    def run(self):
        results = []
        # Task workers can wait on the judge without occupying model slots. Criterion
        # requests share one bounded pool across every task in this allocation.
        with (
            ThreadPoolExecutor(self.c.get("grade_concurrency", 128)) as grades,
            ThreadPoolExecutor(self.c.get("task_concurrency", 64)) as tasks,
        ):
            futures = [tasks.submit(self.one, t, grades) for t in self.tasks]
            for future in as_completed(futures):
                results.append(future.result())
                summary = self.summary(results)
                atomic_json(self.root / "progress.json", summary)
                print(json.dumps(summary), flush=True)
        selected = [
            json.loads(Path(r["selected_rollout"]).read_text())
            for r in results
            if r["status"] == "accepted"
        ]
        write_rows(self.root / "selected-rollouts.jsonl", selected)
        write_rows(self.root / "selected-tasks.jsonl", [self.selected_task(r) for r in selected])
        write_rows(self.root / "selection.jsonl", sorted(results, key=lambda r: r["task_id"]))
        errors = sum(r["status"].endswith("error") for r in results)
        failed = systemic(errors, len(self.tasks)) and "Systemic teacher errors; see failure.json"
        return finish(self.root, self.summary(results), failed)
