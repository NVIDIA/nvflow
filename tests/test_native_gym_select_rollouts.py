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
"""Tests for leaving Gym's selected row for each rollout in a chunk's rollouts file."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvflow.integrations.nemo_gym.native_contract import gym_log_path_for
from nvflow.integrations.nemo_gym.native_sharding import (
    NativeGymShardError,
    publish_rollout_completion,
)
from nvflow.integrations.nemo_gym.workers.select_rollouts import select_rollouts

# A chunk of four questions tried twice, as a smoke run saved it: the judge's
# reply held no verdict for both tries of question 0, so Gym graded them zero,
# re-judged them after collecting, and appended the re-judged rows.
COLLECTED = [(3, 0), (1, 1), (1, 0), (3, 1), (2, 0), (2, 1), (0, 1), (0, 0)]
REJUDGED = [(0, 0), (0, 1)]


def _row(task: int, rollout: int, **fields: object) -> bytes:
    row = {"_ng_task_index": task, "_ng_rollout_index": rollout, "reward": 0.0, **fields}
    return (json.dumps(row) + "\n").encode()


def _write(path: Path, lines: list[bytes]) -> list[int]:
    path.write_bytes(b"".join(lines))
    offsets, offset = [], 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)
    return offsets


def _install_rollout_store(monkeypatch: pytest.MonkeyPatch, store: type) -> None:
    store_module = types.ModuleType("nemo_gym.rollouts.rollout_store")
    store_module.RolloutStore = store  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nemo_gym", types.ModuleType("nemo_gym"))
    monkeypatch.setitem(sys.modules, "nemo_gym.rollouts", types.ModuleType("nemo_gym.rollouts"))
    monkeypatch.setitem(sys.modules, "nemo_gym.rollouts.rollout_store", store_module)


@pytest.fixture
def gym_selects(monkeypatch: pytest.MonkeyPatch) -> dict[Path, list[int]]:
    """Stand in for Gym's rollout store, selecting the rows at the offsets given per file."""
    selected: dict[Path, list[int]] = {}

    class _Store:
        def __init__(self, output: Path) -> None:
            self.output = output

        def selected_records(self, disposition: str) -> dict[tuple[str, int], SimpleNamespace]:
            if disposition != "success":
                return {}
            return {
                (f"rollout-{index}", 0): SimpleNamespace(path=self.output, offset=offset)
                for index, offset in enumerate(selected[self.output])
            }

    class RolloutStore:
        @staticmethod
        def read(output: Path) -> _Store | None:
            return _Store(output) if output in selected else None

    _install_rollout_store(monkeypatch, RolloutStore)
    return selected


def test_rows_gym_superseded_are_removed_and_its_full_log_kept(
    tmp_path: Path, gym_selects: dict[Path, list[int]]
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    collected = [_row(task, rollout) for task, rollout in COLLECTED]
    rejudged = [_row(task, rollout, _ng_rejudged_failure_id="saved") for task, rollout in REJUDGED]
    offsets = _write(rollouts, collected + rejudged)
    inputs = tmp_path / "rollouts_materialized_inputs.jsonl"
    inputs.write_bytes(b"".join(_row(task, rollout) for task, rollout in sorted(COLLECTED)))
    marker = tmp_path / "completion.json"
    with pytest.raises(NativeGymShardError, match="duplicate"):
        publish_rollout_completion(inputs, rollouts, marker)
    gym_selects[rollouts] = offsets[:6] + offsets[8:]
    gym_inode = rollouts.stat().st_ino
    gym_log = Path(gym_log_path_for(rollouts))

    assert select_rollouts(rollouts, gym_log) == 2

    assert rollouts.read_bytes() == b"".join(collected[:6] + rejudged)
    assert gym_log.read_bytes() == b"".join(collected + rejudged)
    assert gym_log.stat().st_ino == gym_inode
    assert publish_rollout_completion(inputs, rollouts, marker).success_count == 8
    assert not list(tmp_path.glob(".rollouts.jsonl.*"))


def test_a_file_with_one_row_per_rollout_is_left_as_it_is_without_asking_gym(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RolloutStore:
        @staticmethod
        def read(output: Path) -> None:
            raise AssertionError(f"Gym was asked to read {output}")

    _install_rollout_store(monkeypatch, RolloutStore)
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED]
    _write(rollouts, lines)
    inode = rollouts.stat().st_ino
    gym_log = Path(gym_log_path_for(rollouts))

    assert select_rollouts(rollouts, gym_log) == 0

    assert rollouts.stat().st_ino == inode
    assert rollouts.read_bytes() == b"".join(lines)
    assert not gym_log.exists()


def test_a_row_is_removed_only_for_another_row_of_its_rollout(
    tmp_path: Path, gym_selects: dict[Path, list[int]]
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    offsets = _write(rollouts, lines)
    gym_selects[rollouts] = offsets[1:6] + offsets[8:]

    assert select_rollouts(rollouts, Path(gym_log_path_for(rollouts))) == 2
    assert rollouts.read_bytes() == b"".join(lines[:6] + lines[8:])


def test_a_row_that_belongs_to_no_rollout_is_never_removed(
    tmp_path: Path, gym_selects: dict[Path, list[int]]
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    unindexed = [
        b'{"reward": 0.0}\n',
        b'{"_ng_task_index": 0, "reward": 0.0}\n',
        b"\n",
        b"[0, 0]\n",
    ]
    lines = unindexed + [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    offsets = _write(rollouts, lines)
    gym_selects[rollouts] = offsets[4:10] + offsets[12:]

    assert select_rollouts(rollouts, Path(gym_log_path_for(rollouts))) == 2
    assert rollouts.read_bytes() == b"".join(lines[:10] + lines[12:])


def test_a_rollout_whose_selection_gym_keeps_among_its_failures_keeps_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    offsets = _write(rollouts, lines)
    # Question 0's second try is selected among the re-judged rows; its first
    # try's selection is a failure, at an offset its rows file also has.
    records = {
        "success": [
            SimpleNamespace(path=rollouts, offset=offset) for offset in offsets[:6] + offsets[9:]
        ],
        "failure": [SimpleNamespace(path=tmp_path / "rollouts_failures.jsonl", offset=offsets[7])],
    }

    class RolloutStore:
        @staticmethod
        def read(output: Path) -> SimpleNamespace:
            return SimpleNamespace(
                selected_records=lambda disposition: dict(enumerate(records.get(disposition, [])))
            )

    _install_rollout_store(monkeypatch, RolloutStore)

    assert select_rollouts(rollouts, Path(gym_log_path_for(rollouts))) == 1
    assert rollouts.read_bytes() == b"".join(lines[:6] + lines[7:])


def test_the_rewritten_file_keeps_gyms_permissions(
    tmp_path: Path, gym_selects: dict[Path, list[int]]
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    offsets = _write(rollouts, [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED])
    rollouts.chmod(0o640)
    gym_selects[rollouts] = offsets[:6] + offsets[8:]

    assert select_rollouts(rollouts, Path(gym_log_path_for(rollouts))) == 2
    assert stat.S_IMODE(rollouts.stat().st_mode) == 0o640


@pytest.mark.parametrize("gym", ["without its rollout store", "without a run to read"])
def test_without_gyms_selection_the_file_is_left_as_it_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gym_selects: dict[Path, list[int]],
    gym: str,
) -> None:
    if gym == "without its rollout store":
        monkeypatch.setitem(sys.modules, "nemo_gym.rollouts.rollout_store", None)
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    _write(rollouts, lines)

    assert select_rollouts(rollouts, Path(gym_log_path_for(rollouts))) == 0
    assert rollouts.read_bytes() == b"".join(lines)


def test_gyms_log_is_never_overwritten(tmp_path: Path, gym_selects: dict[Path, list[int]]) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    offsets = _write(rollouts, lines)
    gym_selects[rollouts] = offsets[:6] + offsets[8:]
    gym_log = Path(gym_log_path_for(rollouts))
    gym_log.write_bytes(b"earlier log\n")

    with pytest.raises(FileExistsError):
        select_rollouts(rollouts, gym_log)

    assert rollouts.read_bytes() == b"".join(lines)
    assert gym_log.read_bytes() == b"earlier log\n"


def test_as_a_module_the_worker_warns_when_rows_stay_repeated(tmp_path: Path) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    lines = [_row(task, rollout) for task, rollout in COLLECTED + REJUDGED]
    _write(rollouts, lines)
    gym_log = Path(gym_log_path_for(rollouts))
    worker = "nvflow.integrations.nemo_gym.workers.select_rollouts"

    # Without a Gym run beside the file, Gym cannot say which row to keep.
    result = subprocess.run(
        [sys.executable, "-m", worker, "--rollouts", str(rollouts), "--gym-log", str(gym_log)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "2 rollout(s)" in result.stdout and "still have more than one row" in result.stdout
    assert rollouts.read_bytes() == b"".join(lines)
    assert not gym_log.exists()
