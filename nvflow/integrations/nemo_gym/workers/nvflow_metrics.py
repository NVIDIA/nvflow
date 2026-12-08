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
"""Write ``nvflow_metrics.json``: Gym's metrics, plus the few that only NVFlow computes.

Gym's ``rollouts_aggregate_metrics.json`` is the source of truth for every metric Gym
or the environment computes. Its keys depend on the environment and the run, so each
of its entries is copied as Gym wrote it, except ``group_level_metrics``, the
per-task metrics, which stay in Gym's file. NVFlow adds, under each entry's
``nvflow`` key, only what Gym records for each rollout but does not aggregate:

- ``mean/tool_calls`` and ``mean/tool_calls/<tool>``: function calls per rollout,
  by tool. A name outside the tools the response lists counts as
  ``invalid_tool_call``; a response that lists none keeps every call's name.
- ``mean/steps``: the agent loop's steps, as the agent records them in
  ``response.metadata``.
- ``stop_reason/<reason>/count`` and ``stop_reason/<reason>/share``: why the agent
  loop ended, as the agent records it in ``response.metadata``.

A run with two or more repeats also gets ``std_across_repeats/<key>`` for each
``mean/`` key. Masked rollouts are left out, as in Gym's means. Tool names are
URL-quoted, as in Gym's slices.

These are stopgaps. A benchmark's metrics belong in its Gym environment's metric
hooks; add one here only while Gym can't compute it, and remove it once Gym does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

KIND = "nvflow_metrics"
SCHEMA_VERSION = 1
INVALID_TOOL = "invalid_tool_call"
NVFLOW_KEY = "nvflow"
PER_TASK_KEY = "group_level_metrics"
ROLLOUT_INDEX = "_ng_rollout_index"
ENVIRONMENT_SERVER = "_ng_environment_server"


class NvflowMetricsError(ValueError):
    """Raised when Gym's metrics or rollouts cannot be read safely."""


@dataclass(frozen=True)
class _Rollout:
    repeat: Any
    offered: frozenset[str]
    calls: Counter[str] = field(default_factory=Counter)
    steps: int | None = None
    stop_reason: str | None = None


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise NvflowMetricsError(f"{path}:{line_number}: a rollout must be an object")
            yield row


def _identity(record: Mapping[str, Any]) -> str:
    agent = record.get("agent_ref")
    name = agent.get("name") if isinstance(agent, Mapping) else None
    return json.dumps([name, record.get(ENVIRONMENT_SERVER)], sort_keys=True, default=str)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rollout(row: Mapping[str, Any]) -> _Rollout:
    response = _mapping(row.get("response"))
    offered = frozenset(
        tool["name"]
        for tool in response.get("tools") or ()
        if isinstance(tool, Mapping) and isinstance(tool.get("name"), str) and tool["name"]
    )
    calls: Counter[str] = Counter()
    for item in response.get("output") or ():
        if isinstance(item, Mapping) and item.get("type") == "function_call":
            name = item.get("name")
            valid = isinstance(name, str) and name and (not offered or name in offered)
            calls[name if valid else INVALID_TOOL] += 1
    metadata = _mapping(response.get("metadata"))
    steps = metadata.get("steps")
    stop_reason = metadata.get("stop_reason")
    return _Rollout(
        repeat=row.get(ROLLOUT_INDEX),
        offered=offered,
        calls=calls,
        steps=int(steps) if isinstance(steps, str) and steps.isdecimal() else None,
        stop_reason=stop_reason if isinstance(stop_reason, str) and stop_reason else None,
    )


def _means(rollouts: Sequence[_Rollout], tools: Sequence[str]) -> dict[str, float]:
    count = len(rollouts)
    means: dict[str, float] = {}
    if tools:
        means["mean/tool_calls"] = sum(sum(r.calls.values()) for r in rollouts) / count
        for tool in tools:
            means[f"mean/tool_calls/{quote(tool, safe='')}"] = (
                sum(r.calls[tool] for r in rollouts) / count
            )
    steps = [r.steps for r in rollouts if r.steps is not None]
    if steps:
        means["mean/steps"] = sum(steps) / len(steps)
    return means


def _sample_std(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def nvflow_metrics(rollouts: Sequence[_Rollout]) -> dict[str, Any]:
    """The metrics NVFlow adds for one Gym entry's scored rollouts."""
    if not rollouts:
        return {}
    called = {name for r in rollouts for name in r.calls}
    tools = sorted({name for r in rollouts for name in r.offered} | called)
    metrics: dict[str, Any] = {"rollouts": len(rollouts), **_means(rollouts, tools)}

    missing_steps = sum(1 for r in rollouts if r.steps is None)
    if missing_steps and missing_steps < len(rollouts):
        metrics["steps/missing_rollouts"] = missing_steps
    reasons = Counter(r.stop_reason for r in rollouts if r.stop_reason is not None)
    for reason, count in sorted(reasons.items()):
        prefix = f"stop_reason/{quote(reason, safe='')}/"
        metrics[prefix + "count"] = count
        metrics[prefix + "share"] = count / len(rollouts)
    missing_reasons = len(rollouts) - sum(reasons.values())
    if reasons and missing_reasons:
        metrics["stop_reason/missing_rollouts"] = missing_reasons

    by_repeat: dict[Any, list[_Rollout]] = defaultdict(list)
    for rollout in rollouts:
        by_repeat[rollout.repeat].append(rollout)
    if len(by_repeat) >= 2:
        per_repeat = [_means(group, tools) for group in by_repeat.values()]
        for key in [key for key in metrics if key.startswith("mean/")]:
            values = [means[key] for means in per_repeat if key in means]
            if len(values) == len(per_repeat):
                metrics[f"std_across_repeats/{key}"] = _sample_std(values)
    return metrics


def build_document(gym_metrics: Path, rollouts: Path, output: Path) -> dict[str, Any]:
    """Return the ``nvflow_metrics.json`` document for one analyzed rollout bundle."""
    entries: list[dict[str, Any]]
    if gym_metrics.is_file():
        raw = gym_metrics.read_bytes()
        loaded = json.loads(raw)
        if not isinstance(loaded, list) or not all(isinstance(e, dict) for e in loaded):
            raise NvflowMetricsError(f"{gym_metrics}: Gym's aggregate metrics must be a list")
        entries = []
        for entry in loaded:
            if NVFLOW_KEY in entry:
                raise NvflowMetricsError(f"{gym_metrics}: a Gym entry already has {NVFLOW_KEY!r}")
            entries.append({key: value for key, value in entry.items() if key != PER_TASK_KEY})
        source: dict[str, Any] | None = {
            "path": os.path.relpath(gym_metrics, output.parent),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    else:
        entries = []
        source = None

    scored: dict[str, list[_Rollout]] = defaultdict(list)
    agents: dict[str, Any] = {}
    for row in _rows(rollouts):
        if row.get("mask_sample"):
            continue
        identity = _identity(row)
        scored[identity].append(_rollout(row))
        agents.setdefault(identity, row.get("agent_ref"))

    if source is None:
        entries = [{"agent_ref": agents[identity]} for identity in sorted(scored)]
    owners = {_identity(entry): index for index, entry in enumerate(entries)}
    owned: dict[int, list[_Rollout]] = defaultdict(list)
    unmatched = 0
    for identity, group in scored.items():
        index = 0 if len(entries) == 1 else owners.get(identity)
        if index is None:
            unmatched += len(group)
            continue
        owned[index].extend(group)
    for index, entry in enumerate(entries):
        entry[NVFLOW_KEY] = nvflow_metrics(owned[index])

    document: dict[str, Any] = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "gym_metrics": source,
        "entries": entries,
    }
    if unmatched:
        document["unmatched_rollouts"] = unmatched
    return document


def write_document(document: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gym-metrics", required=True, type=Path)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        document = build_document(args.gym_metrics, args.rollouts, args.output)
    except (OSError, ValueError) as exc:
        print(f"nvflow_metrics: {exc}", file=sys.stderr)
        return 1
    write_document(document, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
