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
"""The standalone metrics tool lays out nvflow_metrics.json and computes nothing itself."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    path = Path(__file__).parents[1] / "projects/finance/scripts/eval_metrics.py"
    spec = importlib.util.spec_from_file_location("finance_eval_metrics", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bundle(root: Path, run: str, entry: dict, group_level_metrics: list | None = None) -> Path:
    job = root / run / "collect-rollouts/secque/jobs/job-1-analyze-rollouts"
    (job / "analysis").mkdir(parents=True)
    (job / "outputs").mkdir()
    gym_entry = {k: v for k, v in entry.items() if k != "nvflow"}
    gym_entry["group_level_metrics"] = group_level_metrics or []
    (job / "outputs/rollouts_aggregate_metrics.json").write_text(json.dumps([gym_entry]))
    document = {
        "kind": "nvflow_metrics",
        "schema_version": 1,
        "gym_metrics": {"path": "../outputs/rollouts_aggregate_metrics.json", "sha256": "0" * 64},
        "entries": [entry],
    }
    (job / "analysis/nvflow_metrics.json").write_text(json.dumps(document))
    return job


def _entry(reward: float, *, extra: dict | None = None) -> dict:
    return {
        "agent_ref": {"name": "agent"},
        "key_metrics": {"mean/reward": reward, **(extra or {})},
        "agent_metrics": {
            "mean/reward": reward,
            "std_across_repeats/mean/reward": 0.01,
            "slices/question_type/Trends/mean/reward": reward / 2,
        },
        "nvflow": {
            "rollouts": 4,
            "mean/tool_calls": 2.5,
            "std_across_repeats/mean/tool_calls": 0.5,
        },
    }


def test_runs_become_columns_with_the_keys_their_files_hold(tmp_path: Path) -> None:
    module = _load_module()
    _bundle(tmp_path, "step-10", _entry(0.5))
    _bundle(tmp_path, "step-2", _entry(0.25, extra={"mean/balanced_accuracy": 0.2}))

    columns = module.find_columns(tmp_path)
    rows = module.metric_rows(columns)

    assert sorted(columns, key=module._natural_key) == ["step-2", "step-10"]
    assert rows == [
        ("gym", "mean/reward"),
        ("gym", "mean/balanced_accuracy"),
        ("gym", "slices/question_type/Trends/mean/reward"),
        ("nvflow", "rollouts"),
        ("nvflow", "mean/tool_calls"),
    ]
    step_10 = columns["step-10"][2]
    assert module._format(*module._value(step_10, "gym", "mean/reward"), True) == "0.5000 ± 0.0100"
    assert module._format(*module._value(step_10, "gym", "mean/balanced_accuracy"), True) == ""
    assert module._format(*module._value(step_10, "nvflow", "mean/tool_calls"), True) == (
        "2.5000 ± 0.5000"
    )
    assert module._format(*module._value(step_10, "nvflow", "rollouts"), True) == "4"


def test_split_rows_average_gyms_own_per_question_rewards(tmp_path: Path) -> None:
    module = _load_module()
    job = _bundle(
        tmp_path,
        "model-a",
        _entry(0.5),
        group_level_metrics=[
            {"_ng_task_index": 0, "mean/reward": 1.0},
            {"_ng_task_index": 1, "mean/reward": 0.5},
            {"_ng_task_index": 2, "mean/reward": 0.0},
        ],
    )
    inputs = [
        {"_ng_task_index": task, "_ng_rollout_index": repeat, "question": f"Question {task}?"}
        for task in range(3)
        for repeat in range(2)
    ]
    (job / "outputs/rollouts_materialized_inputs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in inputs)
    )
    split = tmp_path / "split.jsonl"
    split.write_text(json.dumps({"question": "question 0?"}) + "\n")

    rows = module.split_rows(module.find_columns(tmp_path), split)

    assert rows["in"]["model-a"] == (1.0, 1)
    assert rows["out"]["model-a"] == (0.25, 2)
