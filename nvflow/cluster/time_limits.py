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
# Adapted from NeMo-Skills (https://github.com/NVIDIA/NeMo-Skills) at commit
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/cluster.py:
# Copyright (c) 2025, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.
"""Job time limits from a cluster configuration's per-partition ``timeouts``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from typing import Any

DEFAULT_TIME_LIMIT = "100-00:00:00"
"""The limit of a partition missing from ``timeouts`` unless ``default_timeout`` is set."""

CHECKPOINT_SAVE_MARGIN = timedelta(minutes=15)
"""Time kept back from training so it can save a checkpoint before the limit."""


def parse_slurm_time(value: str) -> timedelta:
    """Parse a Slurm time, or NeMo-RL's ``DD:HH:MM:SS``.

    Slurm accepts minutes, minutes:seconds, hours:minutes:seconds, days-hours,
    days-hours:minutes and days-hours:minutes:seconds.
    """
    days = hours = minutes = seconds = 0
    with_days = "-" in value
    if with_days:
        day_part, value = value.split("-", 1)
        days = int(day_part)
    parts = [int(part) for part in value.split(":")]
    if len(parts) == 4 and days == 0:
        days, hours, minutes, seconds = parts
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        if with_days:
            hours, minutes = parts
        else:
            minutes, seconds = parts
    elif len(parts) == 1:
        if with_days:
            hours = parts[0]
        else:
            minutes = parts[0]
    else:
        raise ValueError(f"Unsupported Slurm time format: {value!r}")
    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def partition_time_limit(
    config: Mapping[str, Any],
    partition: str | None,
    *,
    with_save_delay: bool = True,
) -> timedelta:
    """Return the time limit of jobs on *partition*, the configured one when omitted.

    With *with_save_delay*, the checkpoint save margin comes off limits longer than it.
    """
    try:
        value = config["timeouts"][partition or config["partition"]]
    except KeyError:
        value = config.get("default_timeout", DEFAULT_TIME_LIMIT)
    limit = parse_slurm_time(value)
    if with_save_delay and limit > CHECKPOINT_SAVE_MARGIN:
        limit -= CHECKPOINT_SAVE_MARGIN
    return limit


def slurm_time_limit(
    config: Mapping[str, Any],
    partition: str | None,
    *,
    with_save_delay: bool = True,
) -> str:
    """Return the time limit as Slurm writes it, ``D-HH:MM:SS``."""
    limit = partition_time_limit(config, partition, with_save_delay=with_save_delay)
    hours, rest = divmod(limit.seconds, 3600)
    return f"{limit.days}-{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def nemo_rl_time_limit(
    config: Mapping[str, Any],
    partition: str | None,
    *,
    with_save_delay: bool = True,
) -> str:
    """Return the time limit as NeMo-RL reads it, ``DD:HH:MM:SS``."""
    limit = partition_time_limit(config, partition, with_save_delay=with_save_delay)
    hours, rest = divmod(limit.seconds, 3600)
    return f"{limit.days:02d}:{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


__all__ = [
    "CHECKPOINT_SAVE_MARGIN",
    "DEFAULT_TIME_LIMIT",
    "nemo_rl_time_limit",
    "parse_slurm_time",
    "partition_time_limit",
    "slurm_time_limit",
]
