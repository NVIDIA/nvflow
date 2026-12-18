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
"""Exercise the finance workflow against native Gym completion records."""

import hashlib
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
from nvfinance.stages.rl.trace_analysis import AnalyzeTracesStage
from nvfinance.utils.evaluation import trace_analysis as worker

from nvflow.execution import PlanningContext, TargetBinding
from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout
from nvflow.integrations.nemo_gym.native_sharding import publish_rollout_completion

CHECKS = {"repeated_tool": {"min_calls": 2}}
CONFIG = {
    "analyzer": "pinned",
    "checks": CHECKS,
    "container": "nemo-skills",
    "collections": {"baseline": "/source run"},
    "output_dir": "/out",
}


def _row(index: int, verdict: str, **extra: object) -> dict:
    return {
        "_ng_task_index": index,
        "_ng_rollout_index": 0,
        "responses_create_params": {
            "input": "question",
            "instructions": "rule",
            "metadata": "PRIVATE",
        },
        "response": {"output": [{"type": "message", "content": verdict}], "usage": "PRIVATE"},
        "reward": 1,
        "grader": "PRIVATE",
        **extra,
    }


def _bundle(root: Path, rows: list[dict]) -> str:
    layout = NativeGymOutputLayout.collection(root)
    files = layout.analyzed_artifacts
    path = Path(files.rollouts)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    Path(files.materialized_inputs).write_bytes(path.read_bytes())
    metrics = Path(layout.nvflow_metrics)
    metrics.parent.mkdir(parents=True)
    metrics.write_text('{"entries":[]}')
    publish_rollout_completion(
        files.materialized_inputs,
        files.rollouts,
        files.completion,
        artifacts={"nvflow_metrics": metrics},
    )
    return str(root)


class _Analyzer:
    revision = "test-1"
    protocol = 1

    def __init__(self, checks: dict):
        assert checks == CHECKS

    def analyze(self, trace: dict) -> dict:
        assert set(trace) == {"responses_create_params", "response"}
        assert set(trace["responses_create_params"]) == {"input", "instructions"}
        assert "PRIVATE" not in json.dumps(trace)
        verdict = trace["response"]["output"][0]["content"]
        return {
            "repeated_tool": {
                "verdict": verdict,
                "event_ids": ["event-2"] if verdict == "observed" else [],
                "reason": "<example>",
            }
        }


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def discover(group: str, name: str) -> list:
        assert group == "nvfinance.trace_analyzers" and name == "pinned"
        return [SimpleNamespace(load=lambda: _Analyzer)]

    monkeypatch.setattr(worker, "entry_points", discover)


def test_plan_is_one_worker_with_declared_outputs() -> None:
    ctx = PlanningContext(
        stage="analyze_traces",
        config=CONFIG,
        launcher_config=CONFIG,
        target=TargetBinding.resolve("test"),
        expname="inspect",
        run_after=(),
    )
    stage = AnalyzeTracesStage()
    stage.validate_config(CONFIG)
    [task] = stage.plan(ctx).tasks
    [command] = task.commands
    args = shlex.split(command.command)
    assert args[:3] == ["python3", "-m", "nvfinance.utils.evaluation.trace_analysis"]
    assert json.loads(args[args.index("--collections") + 1]) == CONFIG["collections"]
    assert json.loads(args[args.index("--checks") + 1]) == CHECKS
    assert command.container == "nemo-skills"
    assert {out.path for out in task.outputs} == {
        "/out/assessments.jsonl",
        "/out/report.html",
        "/out/summary.json",
        "/out/completion.json",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"collections": {"candidate": "/other"}},
        {"collections": {"baseline": "/source/../x"}},
        {"output_dir": "/source run/subdir"},
        {"output_dir": "out"},
        {"analyzer": "a.module"},
        {"checks": {"custom": True}},
        {"cheks": CHECKS},
    ],
)
def test_invalid_plan(change: dict) -> None:
    with pytest.raises(ValueError):
        AnalyzeTracesStage().validate_config({**CONFIG, **change})


@pytest.mark.usefixtures("provider")
def test_comparison_and_coverage(tmp_path: Path) -> None:
    sources = {
        "baseline": _bundle(
            tmp_path / "base",
            [
                _row(1, "observed", obs_tool_calls_total=4),
                _row(2, "not_observed"),
                _row(3, "error"),
                _row(4, "not_observed"),
                _row(5, "observed", mask_sample=True),
                _row(6, "observed", instance_config={"mask_sample": True}),
            ],
        ),
        "candidate": _bundle(
            tmp_path / "candidate",
            [
                _row(2, "observed", obs_tool_calls_total=0),
                _row(1, "not_observed", obs_tool_calls_total=1),
                _row(3, "insufficient_evidence"),
                _row(
                    4,
                    "observed",
                    responses_create_params={"input": "changed", "instructions": "rule"},
                ),
            ],
        ),
    }
    out = tmp_path / "report"
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert summary == json.loads((out / "summary.json").read_text())
    baseline = summary["collections"]["baseline"]
    assert baseline["assessed"] == 4 and baseline["masked"] == 2
    assert baseline["metrics"]["obs_tool_calls_total"] == {"reported": 1, "mean": 4}
    assert baseline["metrics"]["obs_agent_reasoning_tokens"] == {"reported": 0, "mean": None}
    diff = summary["comparison"]
    assert (diff["matched"], diff["baseline_only"], diff["candidate_only"]) == (3, 1, 1)
    assert diff["checks"]["repeated_tool"] == {"assessable": 2, "new_hits": 1, "resolved_hits": 1}
    assert diff["metrics"]["obs_tool_calls_total"] == {"reported_pairs": 1, "mean_delta": -3}
    text = (out / "assessments.jsonl").read_text()
    assert "PRIVATE" not in text and "question" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 8 and rows[0]["pair_key"] == rows[5]["pair_key"]
    report = (out / "report.html").read_text()
    assert "event-2" in report and "&lt;example&gt;" in report and "<example>" not in report
    hashes = json.loads((out / "completion.json").read_text())["artifacts_sha256"]
    assert set(hashes) == {"assessments.jsonl", "summary.json", "report.html"}
    for name, digest in hashes.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert (out / "assessments.jsonl").read_text() == text


@pytest.mark.usefixtures("provider")
@pytest.mark.parametrize("target", ["metrics", "rollouts", "inputs"])
def test_modified_evidence_rejected(tmp_path: Path, target: str) -> None:
    source = _bundle(tmp_path / "base", [_row(1, "observed")])
    layout = NativeGymOutputLayout.collection(source)
    files = layout.analyzed_artifacts
    path = Path(
        {
            "metrics": layout.nvflow_metrics,
            "rollouts": files.rollouts,
            "inputs": files.materialized_inputs,
        }[target]
    )
    path.write_bytes(b" " + path.read_bytes())
    with pytest.raises(ValueError, match="completion evidence"):
        worker.analyze_traces({"baseline": source}, tmp_path / "out", "pinned", CHECKS)
    assert not (tmp_path / "out/completion.json").exists()


@pytest.mark.usefixtures("provider")
def test_rejects_unsafe_output_and_bad_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _bundle(tmp_path / "base", [_row(1, "observed")])
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="separate"):
        worker.analyze_traces({"baseline": source}, alias / "out", "pinned", CHECKS)
    monkeypatch.setattr(
        _Analyzer, "analyze", lambda *_: {"repeated_tool": {"verdict": "observed", "event_ids": []}}
    )
    with pytest.raises(ValueError, match="evidence"):
        worker.analyze_traces({"baseline": source}, tmp_path / "out", "pinned", CHECKS)
    assert not (tmp_path / "out/completion.json").exists()


@pytest.mark.usefixtures("provider")
def test_provider_required_and_versioned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _bundle(tmp_path / "base", [_row(1, "observed")])
    monkeypatch.setattr(_Analyzer, "protocol", 2)
    with pytest.raises(ValueError, match="protocol"):
        worker.analyze_traces({"baseline": source}, tmp_path / "out", "pinned", CHECKS)
    monkeypatch.setattr(worker, "entry_points", lambda **kwargs: [])
    with pytest.raises(ValueError, match="found 0"):
        worker.analyze_traces({"baseline": source}, tmp_path / "out", "pinned", CHECKS)
    assert not (tmp_path / "out/completion.json").exists()
