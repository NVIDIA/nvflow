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
"""Match saved attempts by task, observable request and repeat, independent of grades."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from nvflow.integrations.nemo_gym.trace_prompts import RUBRICS
from nvflow.utils.trace_io import check_separation, digest

FILES = ("pairs.jsonl", "summary.json", "report.html")
OPTIONS = {
    "collections",
    "output_dir",
    "mode",
    "judge",
    "max_pairs",
    "max_input_chars",
    "oversize_policy",
    "sampling",
    "concurrency",
    "reference_use",
    "dimension",
    "prompt",
    "ai_summary",
    "summary_prompt",
}
SUMMARY_OPTIONS = {"reports", "output_dir", "ai_summary", "prompt"}
MODES = ("models", "checkpoints", "repeats")
DEFAULT_INPUT_CHARS = 128_000
METRICS = ("obs_tool_calls_total", "obs_tool_err_model_total", "obs_agent_output_tokens")
REQUEST_FIELDS = ("input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "text")


def validate_options(config: dict) -> None:
    mode = config.get("mode")
    if mode not in MODES:
        raise ValueError("mode must be models, checkpoints or repeats")
    sources = config.get("collections")
    expected = {"candidate"} if mode == "repeats" else {"baseline", "candidate"}
    if not isinstance(sources, dict) or sources.keys() != expected:
        raise ValueError(f"{mode} requires collections {sorted(expected)}")
    _paths([*sources.values(), config.get("output_dir")])
    dimension = config.get("dimension", "overall")
    if not isinstance(dimension, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", dimension):
        raise ValueError("Use a short dimension name in snake_case")
    _prompt(config.get("prompt", RUBRICS.get(dimension)))
    if "prompt" in config and config.get("judge", "offline") != "arena":
        raise ValueError("A comparison prompt requires judge: arena")
    if type(config.get("ai_summary", False)) is not bool or (
        config.get("ai_summary") and config.get("judge") != "arena"
    ):
        raise ValueError("ai_summary must be a boolean and requires judge: arena when enabled")
    if "summary_prompt" in config:
        if not config.get("ai_summary"):
            raise ValueError("summary_prompt requires ai_summary")
        _prompt(config["summary_prompt"])
    if config.get("judge", "offline") not in ("offline", "arena"):
        raise ValueError("judge must be offline or arena")
    if config.get("sampling", "random") not in (
        "random",
        "outcome_change",
        "tool_gap",
        "token_gap",
    ):
        raise ValueError("Unknown sampling strategy")
    width = config.get("concurrency", 1)
    if type(width) is not int or not 1 <= width <= 32:
        raise ValueError("concurrency must be an integer from 1 to 32")
    limit = config.get("max_pairs", 50)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_pairs must be a positive integer for Arena sampling")
    budget = config.get("max_input_chars", DEFAULT_INPUT_CHARS)
    if type(budget) is not int or budget < 1:
        raise ValueError("max_input_chars must be a positive integer")
    if config.get("oversize_policy", "skip") not in ("skip", "compact_tool_results"):
        raise ValueError("oversize_policy must be skip or compact_tool_results")
    if config.get("reference_use", "analysis_only") not in ("analysis_only", "distillation"):
        raise ValueError("reference_use must be analysis_only or distillation")
    if mode != "models" and "reference_use" in config:
        raise ValueError("reference_use applies only to models")


def validate_summary(config: dict) -> None:
    reports = config.get("reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("reports must list comparison directories")
    _paths([*reports, config.get("output_dir")])
    if type(config.get("ai_summary", False)) is not bool:
        raise ValueError("ai_summary must be a boolean")
    if "prompt" in config:
        if not config.get("ai_summary"):
            raise ValueError("A summary prompt requires ai_summary")
        _prompt(config["prompt"])


def _prompt(value: object) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 4000 or "\x00" in value:
        raise ValueError(
            "Provide a non-empty prompt of up to 4000 characters for a custom dimension or override"
        )


def _paths(paths: list) -> None:
    if any(
        not isinstance(p, str)
        or not p.startswith("/")
        or p.startswith("//")
        or ".." in PurePosixPath(p).parts
        or "\x00" in p
        for p in paths
    ):
        raise ValueError("Use absolute target paths without '..'")
    check_separation([PurePosixPath(p) for p in paths])


def visible_request(row: dict) -> dict:
    request = row.get("responses_create_params")
    if not isinstance(request, dict) or not isinstance(request.get("input"), str | list):
        raise ValueError("Missing Gym request input")
    return {k: request[k] for k in REQUEST_FIELDS if k in request}


def _reward(row: dict) -> float | None:
    """Keep normalized partial credit separate from missing or failed grading."""
    reward = row.get("reward")
    evaluations = row.get("judge_evaluations")
    if (
        type(reward) not in (int, float)
        or not 0 <= reward <= 1
        or row.get("judge_error")
        or row.get("verification_skipped")
        or row.get("rubric_unresolved")
        or row.get("invalid_judge_response")
        or row.get("invalid_gen_base")
        or row.get("invalid_base_gen")
        or (
            isinstance(evaluations, list)
            and any(
                isinstance(item, dict) and item.get("verdict_label") == "JUDGE_ERROR"
                for item in evaluations
            )
        )
    ):
        return None
    return float(reward)


@dataclass(frozen=True)
class Attempt:
    task: str
    rollout: int
    source: str
    line: int
    offset: int
    sha256: str
    reward: float | None
    metrics: dict

    @property
    def outcome(self) -> str:
        if self.reward is None:
            return "unknown"
        if 0 < self.reward < 1:
            return "partial"
        return "pass" if self.reward else "fail"

    def read(self, path: Path) -> dict:
        with path.open("rb") as stream:
            stream.seek(self.offset)
            raw = stream.readline()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("Rollout changed before judging")
        return json.loads(raw)

    def reference(self) -> dict:
        return {
            "source": self.source,
            "line": self.line,
            "rollout": self.rollout,
            "outcome": self.outcome,
            "reward": self.reward,
            "metrics": self.metrics,
        }


def index_attempts(label: str, path: Path, expected: str) -> tuple[dict, int]:
    """Keep offsets instead of retaining every prompt, tool result and model output."""
    attempts = {}
    masked = offset = 0
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            checksum.update(raw)
            start = offset
            offset += len(raw)
            row = json.loads(raw)
            instance = row.get("instance_config")
            if row.get("mask_sample") or (
                isinstance(instance, dict) and instance.get("mask_sample")
            ):
                masked += 1
                continue
            rollout = row["_ng_rollout_index"]
            if type(rollout) is not int or rollout < 0:
                raise ValueError(f"Invalid rollout index at {label} line {line}")
            task = digest([row["_ng_task_index"], row.get("_ng_task_id"), visible_request(row)])
            if (task, rollout) in attempts:
                raise ValueError(f"Duplicate attempt at {label} line {line}")
            metrics = {}
            for name in METRICS:
                value = row.get(name)
                if (
                    type(value) in (int, float)
                    and value >= 0
                    and (type(value) is int or value.is_integer())
                ):
                    metrics[name] = int(value)
            attempts[task, rollout] = Attempt(
                task,
                rollout,
                label,
                line,
                start,
                hashlib.sha256(raw).hexdigest(),
                _reward(row),
                metrics,
            )
    if checksum.hexdigest() != expected:
        raise ValueError("Rollouts changed during indexing")
    return attempts, masked


def match(attempts: dict[str, dict]) -> list[tuple[Attempt, Attempt]]:
    """Use each attempt at most once. Keep equal-score examples and both failures."""
    right = attempts["candidate"]
    if "baseline" in attempts:
        left = attempts["baseline"]
        return [(left[key], right[key]) for key in sorted(left.keys() & right.keys())]
    groups: dict[str, list[Attempt]] = defaultdict(list)
    for key in sorted(right):
        groups[key[0]].append(right[key])
    pairs = []
    for group in groups.values():
        # Contrast success with failure first. Pair remaining attempts by repeat index.
        passes = [r for r in group if r.outcome == "pass"]
        failures = [r for r in group if r.outcome == "fail"]
        used: set[int] = set()
        for a, b in zip(passes, failures, strict=False):
            pairs.append((a, b) if a.rollout < b.rollout else (b, a))
            used.update((a.rollout, b.rollout))
        remaining = [r for r in group if r.rollout not in used]
        pairs.extend(zip(remaining[::2], remaining[1::2], strict=False))
    return pairs


def describe(pairs: list[tuple[Attempt, Attempt]], candidate: dict) -> list[dict]:
    """Identify a successful learner attempt on the exact request, when one exists."""
    successes: dict[str, int] = {}
    for key in sorted(candidate):
        attempt = candidate[key]
        if attempt.outcome == "pass":
            successes.setdefault(attempt.task, attempt.line)
    records = []
    for i, (left, right) in enumerate(pairs, 1):
        records.append(
            {
                "id": f"P{i}",
                "task": left.task,
                "left": left.reference(),
                "right": right.reference(),
                "outcome": f"{left.outcome}/{right.outcome}",
                "candidate_success_line": successes.get(left.task),
                "reviews": {},
            }
        )
    return records


def sample_indices(pairs: list[tuple[Attempt, Attempt]], config: dict) -> list[int]:
    """Prioritize contrasts, then fill remaining slots by deterministic hash order."""
    method = config.get("sampling", "random")

    def rank(index: int) -> tuple[int, str]:
        a, b = pairs[index]
        score = 0
        if method == "outcome_change":
            score = int(a.reward is not None and b.reward is not None and a.outcome != b.outcome)
        elif method in ("tool_gap", "token_gap"):
            key = "obs_tool_calls_total" if method == "tool_gap" else "obs_agent_output_tokens"
            score = (
                abs(a.metrics[key] - b.metrics[key])
                if key in a.metrics and key in b.metrics
                else -1
            )
        return -score, digest([a.task, a.rollout, b.rollout])

    return sorted(range(len(pairs)), key=rank)[: config.get("max_pairs", 50)]
