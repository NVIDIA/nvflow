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
"""Leave the row Gym selected for each rollout in a chunk's rollouts file.

Gym appends outcomes to its rollouts file. When it re-judges an answer whose
judge reply it could not grade, or runs a rollout again, it adds a row for a
rollout that already has one, and its store selects the later row. NVFlow's
completion check, merge and analysis read one row per rollout, so after Gym
finishes, a rollout with more than one row keeps only the one Gym selected.
Gym's full log moves beside the file, and the chunk script moves it back before
Gym runs the chunk again. A file in which no rollout has more than one row is
left as it is, without asking Gym.

Runs inside the Gym venv; with a Gym that has no rollout store, the file is
left as it is.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from collections import Counter
from pathlib import Path

from nvflow.integrations.nemo_gym.native_sharding import (
    ROLLOUT_INDEX_KEY,
    TASK_INDEX_KEY,
    sync_directory,
)
from nvflow.utils import setup_logger

logger = setup_logger(__name__)

# The dispositions Gym selects a rollout's outcome under; a rollout has one at most.
_DISPOSITIONS = ("success", "failure", "omitted")


def _selected_offsets(rollouts: Path) -> set[int]:
    """Return the byte offsets in *rollouts* of the rows Gym's store selects."""
    try:
        from nemo_gym.rollouts.rollout_store import RolloutStore
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("nemo_gym"):
            raise
        # Gym added its rollout store before it began superseding rows.
        logger.warning("This Gym has no rollout store to select rows with")
        return set()
    store = RolloutStore.read(rollouts)
    if store is None:
        logger.warning("Gym has no run to select rows from in %s", rollouts)
        return set()
    target = rollouts.resolve()
    return {
        record.offset
        for disposition in _DISPOSITIONS
        for record in store.selected_records(disposition).values()
        if Path(record.path).resolve() == target
    }


def _rollouts_by_offset(rollouts: Path) -> dict[int, tuple[int | str, int | str]]:
    """Map each row's byte offset to its rollout.

    A row that is not a JSON object with both index fields belongs to no
    rollout; the completion check reports it.
    """
    rollout_of: dict[int, tuple[int | str, int | str]] = {}
    offset = 0
    with rollouts.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                task, rollout = row.get(TASK_INDEX_KEY), row.get(ROLLOUT_INDEX_KEY)
                if isinstance(task, int | str) and isinstance(rollout, int | str):
                    rollout_of[offset] = (task, rollout)
            offset += len(line)
    return rollout_of


def superseded_offsets(rollouts: Path) -> set[int]:
    """Return the byte offsets of rows another row of the same rollout supersedes.

    Gym is asked only when a rollout has more than one row.
    """
    rollout_of = _rollouts_by_offset(rollouts)
    repeated = {rollout for rollout, rows in Counter(rollout_of.values()).items() if rows > 1}
    if not repeated:
        return set()
    selected = _selected_offsets(rollouts)
    chosen = {rollout_of[offset] for offset in selected if offset in rollout_of}
    if repeated - chosen:
        logger.warning(
            "%d rollout(s) in %s still have more than one row, so the completion check "
            "will refuse the chunk",
            len(repeated - chosen),
            rollouts,
        )
    return {
        offset
        for offset, rollout in rollout_of.items()
        if offset not in selected and rollout in chosen
    }


def select_rollouts(rollouts: Path, gym_log: Path) -> int:
    """Remove the rows another row of their rollout supersedes, keeping Gym's full log at *gym_log*.

    Returns how many rows were removed.
    """
    superseded = superseded_offsets(rollouts)
    if not superseded:
        return 0
    if gym_log.exists():
        raise FileExistsError(f"{gym_log} already holds Gym's log; restore it before selecting")
    descriptor, raw_temporary = tempfile.mkstemp(
        prefix=f".{rollouts.name}.",
        suffix=".tmp",
        dir=rollouts.parent,
    )
    temporary = Path(raw_temporary)
    try:
        with os.fdopen(descriptor, "wb") as destination, rollouts.open("rb") as source:
            # mkstemp creates the file readable by its owner alone; keep Gym's mode.
            os.fchmod(destination.fileno(), stat.S_IMODE(os.fstat(source.fileno()).st_mode))
            offset = 0
            for line in source:
                if offset not in superseded:
                    destination.write(line)
                offset += len(line)
            destination.flush()
            os.fsync(destination.fileno())
        # Renaming keeps the identity of Gym's file. Interrupted between the two
        # renames, only the log is left, and the chunk script moves it back.
        os.replace(rollouts, gym_log)
        os.replace(temporary, rollouts)
    finally:
        temporary.unlink(missing_ok=True)
    sync_directory(rollouts.parent)
    return len(superseded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--gym-log", type=Path, required=True)
    args = parser.parse_args()
    removed = select_rollouts(args.rollouts, args.gym_log)
    if removed:
        logger.info(
            "Removed %d row(s) Gym superseded from %s; Gym's full log is at %s",
            removed,
            args.rollouts,
            args.gym_log,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
