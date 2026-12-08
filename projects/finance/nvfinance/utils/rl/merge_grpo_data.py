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

"""Merge datasets' GRPO splits for one Gym environment into one train and one validation file.

``splits`` maps each dataset's name to the folder ``prepare_grpo_data`` wrote, which holds
``{env_name}/train.jsonl`` and ``val.jsonl`` under a ``split.done`` marker. The merge keeps
every dataset's training rows in ``train.jsonl`` and its validation rows in ``val.jsonl``,
each shuffled with ``seed``, publishes a ``split.done`` of its own, and counts each
dataset's rows in ``report.json``. The job fails when a split is incomplete, or when a
question, by its ``uuid``, is in two places: the datasets are parts of one question set.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nvflow.stages.data.split_contract import publish_split_marker, validate_split_marker
from nvflow.utils.jsonl import iter_jsonl, write_jsonl, write_stats_json

SPLIT_FILES = {"train": "train.jsonl", "val": "val.jsonl"}


def merge(
    splits: Mapping[str, Path], output_dir: Path, *, env_name: str, seed: int
) -> dict[str, Any]:
    """Write the merged split under ``output_dir/env_name`` and return its report."""
    rows: dict[str, list[dict[str, Any]]] = {part: [] for part in SPLIT_FILES}
    counts: dict[str, dict[str, int]] = {}
    seen: dict[str, str] = {}
    for name, folder in splits.items():
        split = Path(folder) / env_name
        validate_split_marker(split)
        counts[name] = {}
        for part, file in SPLIT_FILES.items():
            records = list(iter_jsonl(split / file, on_error="raise"))
            for record in records:
                question = str(record["uuid"])
                if question in seen:
                    raise ValueError(f"question {question} is in both {seen[question]} and {name}")
                seen[question] = f"{name} {part}"
            rows[part].extend(records)
            counts[name][part] = len(records)

    merged = output_dir / env_name
    merged.mkdir(parents=True, exist_ok=True)
    shuffle = random.Random(seed)
    for part, file in SPLIT_FILES.items():
        shuffle.shuffle(rows[part])
        with write_jsonl(merged / file) as stream:
            for record in rows[part]:
                stream.write(record)
    report = {"datasets": counts, **{part: len(records) for part, records in rows.items()}}
    write_stats_json(merged / "report.json", report)
    publish_split_marker(merged)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--splits", required=True, help='JSON {"name": "<prepare_grpo_data output>"}'
    )
    parser.add_argument("--env_name", default="finance_sec_search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    splits = json.loads(args.splits)
    if not isinstance(splits, dict) or not splits:
        parser.error("--splits must map dataset names to folders")
    report = merge(
        {name: Path(folder) for name, folder in splits.items()},
        args.output_dir,
        env_name=args.env_name,
        seed=args.seed,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
