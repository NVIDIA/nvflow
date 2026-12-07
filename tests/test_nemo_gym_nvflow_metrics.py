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
"""nvflow_metrics.json carries Gym's metrics as Gym wrote them, plus only what Gym doesn't compute."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from nvflow.integrations.nemo_gym.workers.nvflow_metrics import (
    NvflowMetricsError,
    build_document,
    main,
)

TOOLS = [{"type": "function", "name": "search"}, {"type": "function", "name": "submit"}]


def _rollout(
    task: int,
    repeat: int,
    calls: list[str],
    *,
    steps: str | None = "3",
    stop_reason: str | None = "done_tool",
    agent: str = "agent",
    masked: bool = False,
) -> dict:
    metadata = {}
    if steps is not None:
        metadata["steps"] = steps
    if stop_reason is not None:
        metadata["stop_reason"] = stop_reason
    return {
        "_ng_task_index": task,
        "_ng_rollout_index": repeat,
        "agent_ref": {"name": agent},
        "mask_sample": masked,
        "reward": 1.0,
        "response": {
            "tools": TOOLS,
            "metadata": metadata,
            "output": [{"type": "function_call", "name": name} for name in calls]
            + [{"type": "function_call_output", "output": "ignored"}],
        },
    }


def _write(tmp_path: Path, entries: list | None, rows: list[dict]) -> tuple[Path, Path, Path]:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    gym_metrics = outputs / "rollouts_aggregate_metrics.json"
    if entries is not None:
        gym_metrics.write_text(json.dumps(entries))
    rollouts = outputs / "rollouts.jsonl"
    rollouts.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return gym_metrics, rollouts, tmp_path / "analysis" / "nvflow_metrics.json"


def _gym_entry(name: str = "agent", metrics: dict | None = None) -> dict:
    return {
        "agent_ref": {"name": name},
        "agent_metrics": {"mean/reward": 0.5, "mean/an_environment_field": 3.0, **(metrics or {})},
        "key_metrics": {"mean/reward": 0.5},
        "repeat_level_metrics": [{"_ng_rollout_index": 0, "mean/reward": 0.5}],
        "group_level_metrics": [{"_ng_task_index": 0, "mean/reward": 0.5}],
        "a_key_gym_adds_later": {"kept": True},
    }


def test_gym_entries_are_copied_as_written_without_per_task_metrics(tmp_path: Path) -> None:
    entry = _gym_entry(metrics={"slices/question_type/Market%20Analysis/mean/reward": 0.25})
    gym_metrics, rollouts, output = _write(tmp_path, [entry], [_rollout(0, 0, ["search"])])

    document = build_document(gym_metrics, rollouts, output)

    [copied] = document["entries"]
    assert {k: v for k, v in copied.items() if k != "nvflow"} == {
        k: v for k, v in entry.items() if k != "group_level_metrics"
    }
    assert document["gym_metrics"] == {
        "path": "../outputs/rollouts_aggregate_metrics.json",
        "sha256": hashlib.sha256(gym_metrics.read_bytes()).hexdigest(),
    }
    assert document["kind"] == "nvflow_metrics" and document["schema_version"] == 1


def test_nvflow_adds_tool_calls_steps_and_stop_reasons_with_their_spread(tmp_path: Path) -> None:
    rows = [
        _rollout(0, 0, ["search", "search", "submit"], steps="4"),
        _rollout(1, 0, ["search", "made_up"], steps="2", stop_reason="max_turns"),
        _rollout(0, 1, ["submit"], steps="1"),
        _rollout(1, 1, ["search", "submit"], steps="3"),
        _rollout(2, 1, ["search"] * 9, masked=True),
    ]
    gym_metrics, rollouts, output = _write(tmp_path, [_gym_entry()], rows)

    metrics = build_document(gym_metrics, rollouts, output)["entries"][0]["nvflow"]

    assert metrics["rollouts"] == 4
    assert metrics["mean/tool_calls"] == 2.0
    assert metrics["mean/tool_calls/search"] == 1.0
    assert metrics["mean/tool_calls/submit"] == 0.75
    assert metrics["mean/tool_calls/invalid_tool_call"] == 0.25
    assert metrics["mean/steps"] == 2.5
    assert metrics["stop_reason/done_tool/count"] == 3
    assert metrics["stop_reason/max_turns/share"] == 0.25
    # Repeat 0 averages 2.5 calls and 3 steps; repeat 1 averages 1.5 and 2.
    assert metrics["std_across_repeats/mean/tool_calls"] == pytest.approx(0.7071067811865476)
    assert metrics["std_across_repeats/mean/steps"] == pytest.approx(0.7071067811865476)
    assert not any(key.startswith("std_across_repeats/stop_reason") for key in metrics)


def test_rollouts_follow_their_agent_and_unknown_agents_are_counted(tmp_path: Path) -> None:
    rows = [
        _rollout(0, 0, ["search"], agent="a"),
        _rollout(0, 0, ["submit", "submit"], agent="b"),
        _rollout(0, 0, ["search"], agent="c"),
    ]
    gym_metrics, rollouts, output = _write(tmp_path, [_gym_entry("a"), _gym_entry("b")], rows)

    document = build_document(gym_metrics, rollouts, output)

    by_agent = {entry["agent_ref"]["name"]: entry["nvflow"] for entry in document["entries"]}
    assert by_agent["a"]["mean/tool_calls/search"] == 1.0
    assert by_agent["b"]["mean/tool_calls/submit"] == 2.0
    assert document["unmatched_rollouts"] == 1


def test_a_missing_gym_file_still_reports_what_nvflow_adds(tmp_path: Path) -> None:
    gym_metrics, rollouts, output = _write(tmp_path, None, [_rollout(0, 0, ["search"])])

    document = build_document(gym_metrics, rollouts, output)

    assert document["gym_metrics"] is None
    [entry] = document["entries"]
    assert set(entry) == {"agent_ref", "nvflow"}
    assert entry["agent_ref"] == {"name": "agent"}
    assert entry["nvflow"]["mean/tool_calls"] == 1.0


def test_agents_without_tools_or_metadata_add_nothing_but_a_count(tmp_path: Path) -> None:
    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "agent_ref": {"name": "agent"},
        "reward": 1.0,
    }
    gym_metrics, rollouts, output = _write(tmp_path, [_gym_entry()], [row])

    assert build_document(gym_metrics, rollouts, output)["entries"][0]["nvflow"] == {"rollouts": 1}


def test_nvflow_never_writes_inside_a_gym_entry(tmp_path: Path) -> None:
    gym_metrics, rollouts, output = _write(
        tmp_path, [{**_gym_entry(), "nvflow": {}}], [_rollout(0, 0, [])]
    )

    with pytest.raises(NvflowMetricsError, match="already has 'nvflow'"):
        build_document(gym_metrics, rollouts, output)


def test_calls_count_by_name_when_the_response_lists_no_tools(tmp_path: Path) -> None:
    row = _rollout(0, 0, ["search", "search"])
    row["response"]["tools"] = []
    row["response"]["output"].append({"type": "function_call"})
    gym_metrics, rollouts, output = _write(tmp_path, [_gym_entry()], [row])

    metrics = build_document(gym_metrics, rollouts, output)["entries"][0]["nvflow"]

    assert metrics["mean/tool_calls/search"] == 2.0
    assert metrics["mean/tool_calls/invalid_tool_call"] == 1.0


def test_command_line_writes_the_document(tmp_path: Path) -> None:
    gym_metrics, rollouts, output = _write(tmp_path, [_gym_entry()], [_rollout(0, 0, ["search"])])

    assert (
        main(
            [
                "--gym-metrics",
                str(gym_metrics),
                "--rollouts",
                str(rollouts),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["entries"][0]["key_metrics"] == {"mean/reward": 0.5}
    assert [path.name for path in output.parent.iterdir()] == ["nvflow_metrics.json"]
