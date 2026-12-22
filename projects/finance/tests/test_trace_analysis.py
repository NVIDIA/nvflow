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
import signal
import subprocess
import sys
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


def test_builtin_completion_without_file_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    output = tmp_path / "report"
    source = _bundle(tmp_path / "run", [_row(0, "answer")])
    args = ({"baseline": source}, output, "builtin", CHECKS)
    result = worker.analyze_traces(*args)
    marker = json.loads((output / "completion.json").read_bytes())
    assert marker["artifacts_sha256"] == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in worker.ARTIFACTS
    }
    assert worker.analyze_traces(*args) == result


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


def _context(config: dict) -> PlanningContext:
    return PlanningContext(
        stage="analyze_traces",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test"),
        expname="inspect",
        run_after=(),
    )


def test_plan_is_one_worker_with_declared_outputs() -> None:
    stage = AnalyzeTracesStage()
    stage.validate_config(CONFIG)
    [task] = stage.plan(_context(CONFIG)).tasks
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


def test_plan_prepends_worker_setup_and_defaults_container() -> None:
    setup = 'export PATH="/opt/analysis/bin:$PATH"'
    config = {**CONFIG, "installation_command": setup}
    del config["container"]
    stage = AnalyzeTracesStage()
    stage.validate_config(config)
    [task] = stage.plan(_context(config)).tasks
    [command] = task.commands
    assert command.container == "nemo-skills"
    assert command.command.startswith(f"set -e\n{setup}\npython3 -m ")
    assert command.command.count(setup) == 1
    assert "installation_command" not in task.parameters
    [custom] = stage.plan(_context({**config, "container": "analysis"})).tasks
    assert custom.commands[0].container == "analysis"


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
def test_only_objects_can_supply_a_nested_mask(tmp_path: Path) -> None:
    rows = [
        _row(1, "observed", instance_config="legacy"),
        _row(2, "not_observed", instance_config=["legacy"]),
        _row(3, "not_observed", instance_config=None),
        _row(4, "observed", instance_config=42, mask_sample=True),
        _row(5, "observed", instance_config={"mask_sample": True}),
    ]
    sources = {"baseline": _bundle(tmp_path / "base", rows)}
    out = tmp_path / "report"
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS)
    baseline = summary["collections"]["baseline"]
    assert (baseline["assessed"], baseline["masked"]) == (3, 2)
    records = (out / "assessments.jsonl").read_text().splitlines()
    assert [json.loads(line)["line"] for line in records] == [1, 2, 3]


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
    assert worker.analyze_traces(sources, out, "pinned", CHECKS) == summary
    assert (out / "assessments.jsonl").read_text() == text


@pytest.mark.usefixtures("provider")
def test_rerun_checks_identity_and_output_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    out = tmp_path / "report"
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS)
    monkeypatch.setattr(_Analyzer, "analyze", lambda *_: pytest.fail("reran a completed analysis"))
    assert worker.analyze_traces(sources, out, "pinned", CHECKS) == summary
    other = {"baseline": _bundle(tmp_path / "other", [_row(1, "not_observed")])}
    with pytest.raises(FileExistsError, match="fresh output_dir"):
        worker.analyze_traces(other, out, "pinned", CHECKS)
    with monkeypatch.context() as change:
        change.setattr(_Analyzer, "revision", "test-2")
        with pytest.raises(FileExistsError, match="fresh output_dir"):
            worker.analyze_traces(sources, out, "pinned", CHECKS)
    with monkeypatch.context() as change:
        change.setattr(_Analyzer, "__init__", lambda *_: None)
        with pytest.raises(FileExistsError, match="fresh output_dir"):
            worker.analyze_traces(sources, out, "pinned", {"repeated_tool": {"min_calls": 3}})
    (out / "report.html").write_text("changed")
    with pytest.raises(ValueError, match="completion evidence"):
        worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert (out / "report.html").read_text() == "changed"


@pytest.mark.usefixtures("provider")
def test_terminated_worker_releases_claim_for_retry(tmp_path: Path) -> None:
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    out = tmp_path / "report"
    # Deliver SIGTERM inside the child only, after the worker has acquired its claim.
    script = """
import signal
from nvfinance.utils.evaluation import trace_analysis as worker

def interrupt(*args):
    signal.raise_signal(signal.SIGTERM)

worker._load = interrupt
worker.main()
"""
    command = [
        sys.executable,
        "-c",
        script,
        "--collections",
        json.dumps(sources),
        "--output_dir",
        str(out),
        "--analyzer",
        "pinned",
        "--checks",
        json.dumps(CHECKS),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 128 + signal.SIGTERM, result.stderr
    assert list(out.iterdir()) == []
    worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert (out / "completion.json").is_file()


@pytest.mark.usefixtures("provider")
def test_concurrent_writer_cannot_take_over_or_release_claim(tmp_path: Path) -> None:
    out = tmp_path / "report"
    out.mkdir()
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    with worker._claim_output(out):
        with pytest.raises(FileExistsError, match="active writer"):
            worker.analyze_traces(sources, out, "pinned", CHECKS)
        assert (out / ".analysis-in-progress").is_dir()
        assert not (out / "completion.json").exists()
    worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert not (out / ".analysis-in-progress").exists()


@pytest.mark.usefixtures("provider")
def test_whole_float_counts_are_normalized(tmp_path: Path) -> None:
    rows = [_row(1, "observed", obs_tool_calls_total=3.0, obs_agent_input_tokens=0.0)]
    out = tmp_path / "report"
    sources = {"baseline": _bundle(tmp_path / "base", rows)}
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS)
    usage = json.loads((out / "assessments.jsonl").read_text())["metrics"]
    assert type(usage["obs_tool_calls_total"]) is int
    assert usage["obs_tool_calls_total"] == 3
    metrics = summary["collections"]["baseline"]["metrics"]
    assert metrics["obs_agent_input_tokens"] == {"reported": 1, "mean": 0}


@pytest.mark.usefixtures("provider")
@pytest.mark.parametrize("count", [True, -1, -2.0, 1.25, "3"])
def test_invalid_counts_do_not_publish(tmp_path: Path, count: object) -> None:
    rows = [_row(1, "observed", obs_agent_input_tokens=count)]
    sources = {"baseline": _bundle(tmp_path / "base", rows)}
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="obs_agent_input_tokens at baseline line 1"):
        worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert not (out / "completion.json").exists()
    assert not (out / ".analysis-in-progress").exists()


@pytest.mark.usefixtures("provider")
@pytest.mark.parametrize(
    "item",
    [
        None,
        [],
        pytest.param({"verdict": "observed"}, id="missing-event-ids"),
        pytest.param({"event_ids": []}, id="missing-verdict"),
    ],
)
def test_malformed_assessments_identify_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, item: object
) -> None:
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    monkeypatch.setattr(_Analyzer, "analyze", lambda *_: {"repeated_tool": item})
    with pytest.raises(ValueError, match="repeated_tool"):
        worker.analyze_traces(sources, tmp_path / "out", "pinned", CHECKS)
    assert not (tmp_path / "out/completion.json").exists()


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


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setenv("TRACE_JUDGE_URL", "https://judge.example.invalid/v1")
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "version-1")
    monkeypatch.setenv("TRACE_JUDGE_KEY", "test-key")
    requests: list = []

    def complete(self, data: str) -> str:
        requests.append(json.loads(data))
        assert "Simplified Chinese" in self.prompt
        return _review()

    monkeypatch.setattr(worker.trace_summary.Synthesizer, "_complete", complete)
    return requests


def _review(ref: str = "baseline.check.repeated_tool") -> str:
    return json.dumps(
        {
            "overview": "检查计算结果的复用。",
            "findings": [
                {
                    "skill": "结果复用",
                    "observation": "<script>example</script>",
                    "hypothesis": "可能遗漏了先前的结果。",
                    "counterpoint": "也可能是主动核验。",
                    "next_test": "比较相同任务首次获得正确结果后的调用次数。",
                    "evidence": [ref],
                }
            ],
        }
    )


def test_summary_plan_is_opt_in() -> None:
    stage = AnalyzeTracesStage()
    [default] = stage.plan(_context(CONFIG)).tasks
    assert "--ai_summary" not in default.commands[0].command
    config = {**CONFIG, "ai_summary": "zh"}
    stage.validate_config(config)
    [task] = stage.plan(_context(config)).tasks
    assert task.commands[0].command == default.commands[0].command + " --ai_summary zh"
    assert "TRACE_JUDGE" not in task.commands[0].command
    with pytest.raises(ValueError, match="ai_summary"):
        stage.validate_config({**CONFIG, "ai_summary": True})


@pytest.mark.parametrize(
    "checks",
    [
        {"repeated_tool": {"min_calls": True}},
        {"repeated_tool": {"min_calls": 1}},
        {"repeated_tool": {"unknown": 1}},
        {"OWN-IF": {"endpoint": "x"}},
        {"misspelled": {}},
    ],
)
def test_builtin_rejects_invalid_checks_when_planning(checks: dict) -> None:
    with pytest.raises(ValueError):
        AnalyzeTracesStage().validate_config({**CONFIG, "analyzer": "builtin", "checks": checks})


def test_builtin_workflow_compares_native_rows_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    workflow = Path(__file__).parents[1] / "workflows/eval/trace-analysis.yaml"
    cfg = yaml.safe_load(workflow.read_text())["stages"]["analyze_traces"]
    cfg.pop("uses")
    assert cfg["analyzer"] == "builtin" and "ai_summary" not in cfg
    stage = AnalyzeTracesStage()
    stage.validate_config(cfg)
    [task] = stage.plan(_context(cfg)).tasks
    assert "--analyzer builtin" in task.commands[0].command
    monkeypatch.setattr(
        worker, "entry_points", lambda **kw: pytest.fail("unexpected plugin lookup")
    )
    row = _row(1, "unused")
    row["response"]["output"] = [
        item
        for key in ("A", "B")
        for item in (
            {
                "type": "function_call",
                "call_id": key,
                "name": "calculator",
                "arguments": '{"a": 3}',
            },
            {"type": "function_call_output", "call_id": key, "output": "3"},
        )
    ]
    sources = {
        "baseline": _bundle(tmp_path / "base", [row]),
        "candidate": _bundle(tmp_path / "cand", [_row(1, "done")]),
    }
    out = tmp_path / "report"
    summary = worker.analyze_traces(sources, out, cfg["analyzer"], cfg["checks"])
    assert summary["comparison"]["checks"]["repeated_tool"]["resolved_hits"] == 1
    assert "output:1, output:2, output:3, output:4" in (out / "report.html").read_text()
    assert (out / "completion.json").is_file()
    monkeypatch.setattr(worker, "_load", lambda *_: _Analyzer(CHECKS))
    with pytest.raises(FileExistsError, match="fresh output_dir"):
        worker.analyze_traces(sources, out, "custom", CHECKS)


@pytest.mark.usefixtures("provider")
def test_summary_uses_all_eligible_rows_and_only_aggregates(
    tmp_path: Path, judge: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        _Analyzer, "labels", {"repeated_tool": "Repeated tool", "other": "hidden"}, raising=False
    )
    rows = [_row(i, "observed", obs_tool_calls_total=4) for i in range(12)]
    for i, row in enumerate(rows):
        row["response"]["output"].append(
            {
                "type": "function_call",
                "name": "private-tool" if i < 11 else "calculator",
                "call_id": "event-2",
                "arguments": "sensitive",
            }
        )
    rows[11]["obs_tool_err_invalid_args"] = 2
    sources = {
        "baseline": _bundle(tmp_path / "base", [*rows, _row(12, "observed", mask_sample=True)]),
        "candidate": _bundle(
            tmp_path / "candidate",
            [
                _row(11, "not_observed", obs_tool_calls_total=6, obs_tool_err_invalid_args=0),
                _row(2, "error", obs_tool_calls_total=100),
                _row(3, "observed"),
            ],
        ),
    }
    out = tmp_path / "out"
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS, "zh")
    [request] = judge
    assert request["checks"] == {"repeated_tool": "Repeated tool"}
    assert request["coverage"]["baseline"] == {"assessed": 12, "masked": 1}
    for term in (
        "question",
        "sensitive",
        "private-tool",
        "event-2",
        "example",
        "test-key",
        "hidden",
        '"line":',
        "reward",
    ):
        assert term not in json.dumps(request)
    assert len(summary["collections"]["baseline"]["examples"]) == 10
    review = summary["ai_summary"]
    assert review["status"] == "complete"
    facts = review["facts"]
    assert request["facts"] == {k: v["stat"] for k, v in facts.items()}
    assert facts["baseline.repeats.calculator"] == {
        "stat": {"attempts": 1, "repeat_hits": 12},
        "examples": [{"baseline": 12}],
    }
    assert facts["baseline.repeats.other"]["stat"]["attempts"] == 11
    assert facts["candidate.repeats.unattributed"]["stat"]["attempts"] == 1
    assert facts["baseline.obs_tool_err_invalid_args"]["stat"] == {
        "mean": 2,
        "reported": 1,
        "assessed": 12,
        "affected": 1,
    }
    assert facts["pairs.obs_tool_err_invalid_args"]["stat"]["mean_delta"] == -2
    assert "baseline.obs_tool_err_usage" not in facts
    assert facts["pairs.check.repeated_tool"]["stat"] == {
        "matched": 3,
        "assessable": 2,
        "persistent_hits": 1,
        "new_hits": 0,
        "resolved_hits": 1,
    }
    assert facts["pairs.repeated_tool.resolved"] == {
        "stat": {"attempts": 1, "calls_reported_pairs": 1, "mean_calls_delta": 2},
        "examples": [{"baseline": 12, "candidate": 1}],
    }
    assert facts["pairs.repeated_tool.persistent"]["stat"] == {
        "attempts": 1,
        "calls_reported_pairs": 0,
    }
    report = (out / "report.html").read_text()
    assert report.index("AI 跨样本能力分析") < report.index("Matched attempts")
    assert "检查计算结果的复用" in report and "baseline L1" in report
    assert "&lt;script&gt;" in report and "<script>" not in report
    for term in ("test-key", "judge.example.invalid", "version-1"):
        assert term not in (out / "summary.json").read_text() + report
    assert worker.analyze_traces(sources, out, "pinned", CHECKS, "zh") == summary
    assert len(judge) == 1
    for language in (None, "en"):
        with pytest.raises(FileExistsError):
            worker.analyze_traces(sources, out, "pinned", CHECKS, language)
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "version-2")
    with pytest.raises(FileExistsError):
        worker.analyze_traces(sources, out, "pinned", CHECKS, "zh")


def test_tool_attribution_is_by_cited_calls() -> None:
    row = _row(1, "observed")
    row["response"]["output"] += [
        {"type": "function_call", "name": "calculator", "id": "a"},
        {"type": "function_call", "name": "web_search"},
        {"type": "function_call", "name": "edgar_search", "id": "b"},
    ]
    findings = {
        "repeated_tool": {
            "verdict": "observed",
            "event_ids": ["nemo-gym-output-2-a", "nemo-gym-output-3-item-3"],
        }
    }
    assert worker.trace_summary.repeated_tools(row, findings) == {"calculator", "web_search"}


@pytest.mark.usefixtures("provider")
def test_overlap_excludes_failed_and_uncertain_checks(
    tmp_path: Path, judge: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    def assess(self, trace):
        x, y = trace["response"]["output"][0]["content"].split()
        return {
            "repeated_tool": {"verdict": x, "event_ids": ["call"]},
            "feedback": {"verdict": y, "event_ids": ["result"]},
        }

    monkeypatch.setattr(_Analyzer, "__init__", lambda *_: None)
    monkeypatch.setattr(_Analyzer, "analyze", assess)
    cases = [
        "observed observed",
        "observed error",
        "not_observed not_observed",
        "not_observed observed",
        "insufficient_evidence observed",
    ]
    sources = {"baseline": _bundle(tmp_path / "base", [_row(i, v) for i, v in enumerate(cases)])}
    worker.analyze_traces(sources, tmp_path / "out", "pinned", {**CHECKS, "feedback": {}}, "zh")
    [request] = judge
    assert request["facts"]["baseline.with_repeat.feedback"] == {"observed": 1, "assessable": 1}
    assert request["facts"]["baseline.without_repeat.feedback"] == {"observed": 1, "assessable": 2}


@pytest.mark.usefixtures("provider")
@pytest.mark.parametrize(
    "invalid", [None, "not-json", _review("missing"), '{"overview": "untrusted", "findings":[]}']
)
def test_summary_failure_keeps_numeric_report(
    tmp_path: Path, judge: list, monkeypatch: pytest.MonkeyPatch, invalid: str | None
) -> None:
    def fail(*args):
        if invalid is None:
            raise TimeoutError("private service error")
        return invalid

    monkeypatch.setattr(worker.trace_summary.Synthesizer, "_complete", fail)
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    out = tmp_path / "out"
    summary = worker.analyze_traces(sources, out, "pinned", CHECKS, "en")
    assert summary["collections"]["baseline"]["checks"]["repeated_tool"]["observed"] == 1
    assert summary["ai_summary"]["status"] == "unavailable"
    assert "Statistics are available" in (out / "report.html").read_text()
    assert (out / "completion.json").exists()
    for term in ("private service error", "untrusted", "not-json", "检查计算结果"):
        assert (
            term not in json.dumps(summary, ensure_ascii=False) + (out / "report.html").read_text()
        )


@pytest.mark.usefixtures("provider")
@pytest.mark.parametrize("masked", [True, False])
def test_summary_abstains_without_definite_verdicts(
    tmp_path: Path, judge: list, masked: bool
) -> None:
    sources = {
        "baseline": _bundle(
            tmp_path / "base", [_row(1, "insufficient_evidence", mask_sample=masked)]
        )
    }
    result = worker.analyze_traces(sources, tmp_path / "out", "pinned", CHECKS, "zh")
    assert result["ai_summary"]["status"] == "insufficient_evidence"
    assert not judge


@pytest.mark.usefixtures("provider")
def test_summary_requires_private_settings_only_on_worker(
    tmp_path: Path, judge: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    out = tmp_path / "out"
    for url in (
        "http://example.invalid",
        "https://user@example.invalid",
        "https://example.invalid/?key=x",
    ):
        monkeypatch.setenv("TRACE_JUDGE_URL", url)
        with pytest.raises(ValueError, match="HTTPS"):
            worker.analyze_traces(sources, out, "pinned", CHECKS, "zh")
    monkeypatch.delenv("TRACE_JUDGE_KEY")
    with pytest.raises(ValueError, match="TRACE_JUDGE_KEY"):
        worker.analyze_traces(sources, out, "pinned", CHECKS, "zh")
    assert "ai_summary" not in worker.analyze_traces(sources, out, "pinned", CHECKS)
    assert not judge


@pytest.mark.usefixtures("provider")
def test_summary_rechecks_source_before_publication(
    tmp_path: Path, judge: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = {"baseline": _bundle(tmp_path / "base", [_row(1, "observed")])}
    out = tmp_path / "out"

    def mutate(*args):
        (tmp_path / "base").rename(tmp_path / "original")
        _bundle(tmp_path / "base", [_row(1, "not_observed")])
        return _review()

    monkeypatch.setattr(worker.trace_summary.Synthesizer, "_complete", mutate)
    with pytest.raises(ValueError, match="changed during synthesis"):
        worker.analyze_traces(sources, out, "pinned", CHECKS, "zh")
    assert not (out / "completion.json").exists()
