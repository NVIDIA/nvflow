#!/usr/bin/env python3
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
"""Lay out eval runs' ``nvflow_metrics.json`` side by side in one shareable CSV.

Point it at a directory whose immediate subdirectories are the runs to compare
(e.g. a checkpoint sweep root): each run's analyzed bundle becomes a column, each
metric a row. It computes nothing itself. The rows are the bundle's headline Gym
metrics, Gym's slices (such as per-question-type accuracy) and the metrics NVFlow
adds, as ``nvflow_metrics.json`` holds them; ``--with-std`` appends each one's
spread across repeats when the file has it.

Pass --split-file <eval.jsonl> to add each run's mean reward over the questions in
the file and over the rest (matched on question text), averaged from Gym's own
per-question rewards.

Usage:
    python projects/finance/scripts/eval_metrics.py <root_dir> [-o out.csv] [--with-std]
                                   [--split-file <eval.jsonl>]

Example:
    # one column per model in an eval campaign:
    python projects/finance/scripts/eval_metrics.py outputs/finance/baselines -o baselines.csv
"""

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

METRICS_FILE = "nvflow_metrics.json"
SPREAD = "std_across_repeats/"

# Smart punctuation -> ASCII so datasets that differ only by curly quotes/dashes
# (e.g. "Uber’s" vs "Uber's") still match on question text.
_PUNCT_FOLD = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
}


def _natural_key(name):
    """Sort key so step10 < step25 < step41 (trailing integer, then name)."""
    nums = re.findall(r"\d+", name)
    return (int(nums[-1]) if nums else math.inf, name)


def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm_q(s):
    """Normalize a question string for cross-dataset matching (uuids differ)."""
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(_PUNCT_FOLD.get(c, c) for c in s)
    return re.sub(r"\s+", " ", s.strip().lower())


def find_columns(root):
    """Map each column label to one entry of a run's ``nvflow_metrics.json``.

    A run with one analyzed bundle and one Gym entry is just the run's name; more
    bundles (benchmarks) or entries (agents) each get their own suffixed column.
    """
    columns = {}
    for run in sorted(
        (p for p in root.iterdir() if p.is_dir()), key=lambda p: _natural_key(p.name)
    ):
        files = sorted(
            path
            for path in run.rglob(METRICS_FILE)
            if path.parent.name == "analysis"
            and path.parent.parent.name == "job-1-analyze-rollouts"
        )
        for path in files:
            document = json.loads(path.read_text(encoding="utf-8"))
            entries = document.get("entries") or []
            cell = path.parents[3].relative_to(run).as_posix()
            for entry in entries:
                label = run.name if len(files) == 1 else f"{run.name}/{cell}"
                if len(entries) > 1:
                    label += f"/{(entry.get('agent_ref') or {}).get('name')}"
                columns[label] = (path, document, entry)
    return columns


def metric_rows(columns):
    """Row keys: headline Gym metrics, then Gym's slices, then NVFlow's, as first seen."""
    headline, slices, nvflow = {}, {}, {}
    for _path, _document, entry in columns.values():
        headline.update(dict.fromkeys(entry.get("key_metrics") or {}))
        slices.update(
            dict.fromkeys(
                sorted(k for k in entry.get("agent_metrics") or {} if k.startswith("slices/"))
            )
        )
        nvflow.update(
            dict.fromkeys(k for k in entry.get("nvflow") or {} if not k.startswith(SPREAD))
        )
    return (
        [("gym", key) for key in headline]
        + [("gym", key) for key in slices]
        + [("nvflow", key) for key in nvflow]
    )


def _value(entry, source, key):
    metrics = (entry.get("key_metrics") or {}) | (entry.get("agent_metrics") or {})
    if source == "nvflow":
        metrics = entry.get("nvflow") or {}
    return metrics.get(key), metrics.get(SPREAD + key)


def _format(value, spread, with_std):
    if value is None:
        return ""
    if isinstance(value, float):
        text = f"{value:.4f}"
        if with_std and isinstance(spread, int | float):
            text += f" ± {spread:.4f}"
        return text
    return str(value)


def split_rows(columns, split_file):
    """Mean of Gym's per-question reward over the questions in *split_file*, and the rest."""
    keys = {_norm_q(row.get("question") or row.get("problem")) for row in _load_jsonl(split_file)}
    rows = {name: {} for name in ("in", "out")}
    for label, (path, document, entry) in columns.items():
        gym_metrics = (document.get("gym_metrics") or {}).get("path")
        if gym_metrics is None:
            continue
        gym_entries = json.loads((path.parent / gym_metrics).read_text(encoding="utf-8"))
        gym_entry = next(
            (e for e in gym_entries if e.get("agent_ref") == entry.get("agent_ref")),
            gym_entries[0],
        )
        inputs = path.parents[1] / "outputs" / "rollouts_materialized_inputs.jsonl"
        questions = {
            row["_ng_task_index"]: _norm_q(row.get("question") or row.get("problem"))
            for row in _load_jsonl(inputs)
        }
        rewards = {"in": [], "out": []}
        for task in gym_entry.get("group_level_metrics") or []:
            reward = task.get("mean/reward")
            if isinstance(reward, int | float):
                side = "in" if questions.get(task.get("_ng_task_index")) in keys else "out"
                rewards[side].append(reward)
        for side, values in rewards.items():
            rows[side][label] = (sum(values) / len(values) if values else None, len(values))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Lay out eval runs' nvflow_metrics.json side by side in one CSV."
    )
    parser.add_argument("root", help="Directory whose immediate subdirs are the runs to compare.")
    parser.add_argument(
        "-o", "--output", default=None, help="Output CSV path (default: <root>/eval_metrics.csv)."
    )
    parser.add_argument(
        "--with-std",
        action="store_true",
        help="Append '± std' (across repeats) where nvflow_metrics.json has it.",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Benchmark eval.jsonl; add each run's mean reward over its questions and the rest.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        sys.exit(f"Not a directory: {root}")
    columns = find_columns(root)
    if not columns:
        sys.exit(f"No {METRICS_FILE} found under {root}")
    labels = sorted(columns, key=_natural_key)

    rows = [
        [f"{source}: {key}"]
        + [_format(*_value(columns[label][2], source, key), args.with_std) for label in labels]
        for source, key in metric_rows(columns)
    ]
    if args.split_file:
        for side, values in split_rows(columns, args.split_file).items():
            name = "questions in the split file" if side == "in" else "other questions"
            rows.append(
                [f"split: mean/reward over {name}"]
                + [_format(values.get(label, (None, 0))[0], None, False) for label in labels]
            )
            rows.append([f"split: {name}"] + [values.get(label, (None, 0))[1] for label in labels])

    out_path = Path(args.output) if args.output else root / "eval_metrics.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric"] + labels)
        writer.writerows(rows)
    print(f"Wrote {out_path}  (columns: {len(labels)})")


if __name__ == "__main__":
    main()
