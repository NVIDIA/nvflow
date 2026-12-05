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
"""Training rows for RL from the tasks that task generation selected.

The `filter` stage of task generation writes `selected-tasks.jsonl`. Its rows are already in the row format
of NeMo Gym's GDP.pdf resources server; this worker adds what the trainer needs and writes the training file:

    single-turn   the row is kept, with `agent_ref` naming the agent that puts the document's page text and
                  page images into the prompt;
    opencode      the request is prefixed with the path of the PDF inside the sandbox, `document_manifest`
                  is emptied and `source_pdf` is made relative to `documents_dir`, which NeMo Gym requires
                  of the PDF it copies into the sandbox.

Order: with `first_pass` `shuffled` every pass over the tasks is shuffled. With `in_order` (the default
here) the first pass is the file's own order, or easiest first when `decisions` (the `filter` stage's
decisions.jsonl, which holds the student's reward on each answer) is given: tasks by the student's mean
reward, highest first. With `draws` (updates x tasks per update) larger than the number of tasks, the file
holds as many passes as the run needs, each later one shuffled. Training reads the file top to bottom.

Writes under `output_dir`:
    train.jsonl       one row per task draw
    completion.json   counts

usage: python -m nvgdp_pdf.rl_tasks --input <selected-tasks.jsonl> --output_dir <folder> --form single-turn
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

# The Gym agent that answers each form of the task.
AGENTS = {"single-turn": "gdp_pdf_simple_agent", "opencode": "gdp_pdf_opencode"}
# Where NeMo Gym's GDP.pdf sandbox server puts the task's document.
SANDBOX_PDF = "/workspace/document.pdf"

Row = dict[str, Any]


def read_rows(path: str | Path) -> list[Row]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def easy_first(tasks: list[Row], decisions: list[Row]) -> list[Row]:
    """Tasks by the student's mean reward, highest first; tasks without a reward follow in file order."""
    means = {}
    for decision in decisions:
        rewards = [r for r in decision.get("student_rewards") or [] if r is not None]
        if rewards:
            means[decision["task_id"]] = sum(rewards) / len(rewards)
    return sorted(tasks, key=lambda task: -means.get(task["verifier_metadata"]["task_id"], -1.0))


def training_row(task: Row, form: str, documents_dir: str = "") -> Row:
    """One task in the form the trainer sends to NeMo Gym."""
    meta = dict(task["verifier_metadata"])
    for field in ("task_id", "prompt", "criteria"):
        if not meta.get(field):
            raise ValueError(f"Task without {field}: {meta.get('task_id')}")
    request = task["responses_create_params"]
    if form == "opencode":
        pdf = Path(str(meta.get("source_pdf") or ""))
        if not pdf.name:
            raise ValueError(f"Task without source_pdf: {meta['task_id']}")
        if pdf.is_absolute():
            if not documents_dir or not pdf.is_relative_to(documents_dir):
                raise ValueError(f"{pdf} is not inside the documents folder {documents_dir!r}")
            pdf = pdf.relative_to(documents_dir)
        meta["source_pdf"] = pdf.as_posix()
        meta["document_manifest"] = ""
        text = f"The document is available at `{SANDBOX_PDF}`.\n\n{meta['prompt']}"
        request = {"input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}]}
    elif not meta.get("document_manifest"):
        raise ValueError(f"Task without document_manifest: {meta['task_id']}")
    return {
        "responses_create_params": request,
        "verifier_metadata": meta,
        "agent_ref": {"type": "responses_api_agents", "name": AGENTS[form]},
    }


def passes(rows: list[Row], draws: int, seed: int, shuffle_first: bool = False) -> list[Row]:
    """Enough passes over the rows for `draws` task draws: the first in order or shuffled, later ones
    shuffled."""
    result = list(rows)
    if shuffle_first:
        random.Random(seed).shuffle(result)
    for number in range(1, math.ceil(draws / len(rows))):
        later = list(rows)
        random.Random(seed + number).shuffle(later)
        result += later
    return result


def convert(config: dict[str, Any]) -> dict[str, Any]:
    form = config["form"]
    if form not in AGENTS:
        raise ValueError(f"Unknown form {form!r}; use one of {sorted(AGENTS)}")
    tasks = read_rows(config["input"])
    if not tasks:
        raise ValueError(f"No task in {config['input']}")
    # A workflow passes every argument, so `none` stands for one that is not given.
    decisions, documents_dir = (
        "" if config.get(name) in (None, "none") else str(config[name])
        for name in ("decisions", "documents_dir")
    )
    first_pass = str(config.get("first_pass") or "in_order")
    if first_pass not in ("in_order", "shuffled"):
        raise ValueError(f"Unknown first_pass {first_pass!r}; use in_order or shuffled")
    if decisions and first_pass == "shuffled":
        raise ValueError(
            "`decisions` orders the first pass: set first_pass to in_order, or decisions to none"
        )
    if decisions:
        tasks = easy_first(tasks, read_rows(decisions))
    rows = [training_row(task, form, documents_dir) for task in tasks]
    rows = passes(
        rows,
        int(config.get("draws") or 0),
        int(config.get("seed") or 0),
        first_pass == "shuffled",
    )
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    counts = {
        "form": form,
        "agent": AGENTS[form],
        "tasks": len(tasks),
        "rows": len(rows),
        "first_pass": "easiest first" if decisions else first_pass,
    }
    (output / "completion.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--form", required=True, choices=sorted(AGENTS))
    parser.add_argument("--documents_dir", default="none")
    parser.add_argument("--decisions", default="none")
    parser.add_argument("--first_pass", default="in_order", choices=["in_order", "shuffled"])
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    print(json.dumps(convert(vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
