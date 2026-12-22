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
"""Exercise shared trace stages with completed Gym bundles and simulated judge outputs."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvflow.execution import PlanningContext, TargetBinding
from nvflow.integrations.nemo_gym import trace_judge, trace_pairs, trace_report
from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout
from nvflow.integrations.nemo_gym.native_sharding import publish_rollout_completion
from nvflow.integrations.nemo_gym.trace_prompts import FOCUSES, instructions
from nvflow.integrations.nemo_gym.workers.analyze_traces import run
from nvflow.stages.nemo_gym import AnalyzeTracesStage, SummarizeTracesStage


def row(task: int, score: float, repeat: int = 0, **extra: object) -> dict:
    return {
        "_ng_task_index": task,
        "_ng_rollout_index": repeat,
        "reward": score,
        "responses_create_params": {"input": f"question {task}", "metadata": "PRIVATE"},
        "response": {"output": []},
        "grader": "PRIVATE",
        **extra,
    }


def bundle(root: Path, rows: list[dict]) -> str:
    layout = NativeGymOutputLayout.collection(root)
    files = layout.analyzed_artifacts
    path = Path(files.rollouts)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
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


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    left = [
        row(0, 1, obs_tool_calls_total=3),
        row(1, 1),
        row(2, 0),
        row(3, 0),
        row(4, 0.5),
        row(5, 1),
        row(6, 1),
    ]
    right = [
        row(4, 0, judge_error="bad"),
        row(3, 0),
        row(1, 1),
        row(2, 1),
        row(0, 0, obs_tool_calls_total=7),
        row(0, 1, 1),
        row(5, 1, responses_create_params={"input": "question 5", "tools": [{"name": "new"}]}),
        row(6, 1, instance_config={"mask_sample": True}),
    ]
    return {
        "mode": "models",
        "collections": {
            "baseline": bundle(tmp_path / "a", left),
            "candidate": bundle(tmp_path / "b", right),
        },
        "output_dir": str(tmp_path / "results"),
    }


def test_pairing_coverage_and_idempotency(cfg: dict) -> None:
    summary = run("compare", cfg)
    stats = summary["stats"]
    assert stats["outcomes"] == {
        "pass/fail": 1,
        "pass/pass": 1,
        "fail/pass": 1,
        "fail/fail": 1,
        "partial/unknown": 1,
    }
    assert stats["also_passed"] == 1 and stats["tasks_with_candidate_failure"] == 2
    assert stats["deltas"]["obs_tool_calls_total"] == {"mean": 4.0, "reported": 1}
    assert summary["study"]["collections"]["candidate"]["masked"] == 1
    assert summary["study"]["collections"]["candidate"]["unpaired"] == 2
    path = Path(cfg["output_dir"]) / "pairs.jsonl"
    pairs = [json.loads(line) for line in path.read_text().splitlines()]
    example = next(r for r in pairs if r["outcome"] == "pass/fail")
    assert (
        example["left"]["line"],
        example["right"]["line"],
        example["candidate_success_line"],
    ) == (1, 5, 6)
    assert "PRIVATE" not in path.read_text()
    assert run("compare", cfg) == summary
    with pytest.raises(FileExistsError):
        run("compare", {**cfg, "mode": "checkpoints"})
    path.write_text("")
    with pytest.raises(ValueError, match="completion evidence"):
        run("compare", cfg)


def test_partial_credit_retains_numbers_and_excludes_ungraded_pairs(tmp_path: Path) -> None:
    left = [
        row(0, 0.875, rubric_partial_credit=0.875),
        row(1, 0.5),
        row(2, 0),
        row(3, 1, invalid_judge_response=True),
        row(4, 0, judge_evaluations=[{"verdict_label": "JUDGE_ERROR"}]),
        row(5, 0, invalid_gen_base=True),
    ]
    right = [row(0, 0.75), row(1, 1), row(2, 0.25), row(3, 0.5), row(4, 0), row(5, 1)]
    out = tmp_path / "out"
    summary = run(
        "compare",
        {
            "mode": "models",
            "collections": {
                "baseline": bundle(tmp_path / "a", left),
                "candidate": bundle(tmp_path / "b", right),
            },
            "output_dir": str(out),
        },
    )
    assert summary["stats"]["outcomes"] == {
        "partial/partial": 1,
        "partial/pass": 1,
        "fail/partial": 1,
        "unknown/partial": 1,
        "unknown/fail": 1,
        "unknown/pass": 1,
    }
    assert summary["stats"]["rewards"] == {
        "reported": 3,
        "left_mean": 1.375 / 3,
        "right_mean": 2 / 3,
        "mean_delta": 0.625 / 3,
    }
    pairs = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
    first = next(p for p in pairs if p["outcome"] == "partial/partial")
    assert first["left"]["reward"] == 0.875 and first["right"]["reward"] == 0.75
    assert first["candidate_success_line"] is None
    assert all(p["left"]["reward"] is None for p in pairs if p["left"]["outcome"] == "unknown")
    assert "Partial" in (out / "report.html").read_text()


def test_repeats_are_disjoint_and_keep_equal_scores(tmp_path: Path) -> None:
    rows = [row(1, n, i) for i, n in enumerate([1, 1, 0, 1, 1])]
    config = {
        "mode": "repeats",
        "collections": {"candidate": bundle(tmp_path / "r", rows)},
        "output_dir": str(tmp_path / "report"),
    }
    summary = run("compare", config)
    assert summary["stats"]["outcomes"] == {"pass/fail": 1, "pass/pass": 1}
    assert summary["study"]["collections"]["candidate"]["unpaired"] == 1
    pairs = [
        json.loads(line) for line in (tmp_path / "report/pairs.jsonl").read_text().splitlines()
    ]
    assert len({p[side]["rollout"] for p in pairs for side in ("left", "right")}) == 4


def test_configurable_prompts_and_stage_commands(cfg: dict) -> None:
    analysis = {
        **cfg,
        "judge": "arena",
        "dimension": "new_rule",
        "max_input_chars": 240000,
        "oversize_policy": "compact_tool_results",
        "prompt": "Check {units} and 'scale'.",
    }
    summary = {"reports": ["/runs/a", "/runs/b"], "output_dir": "/runs/out", "ai_summary": True}
    for stage, options in [(AnalyzeTracesStage(), analysis), (SummarizeTracesStage(), summary)]:
        config = {**options, "contract_version": 1, "container": "nemo-gym"}
        stage.validate_config(config)
        ctx = PlanningContext(
            stage="analyze",
            config=config,
            launcher_config=config,
            target=TargetBinding.resolve("test"),
            expname="inspect",
            run_after=(),
        )
        [task] = stage.plan(ctx).tasks
        [command] = task.commands
        args = shlex.split(command.command)
        assert json.loads(args[args.index("--options") + 1]) == options
        assert args[args.index("--operation") + 1] == stage.operation
        assert {Path(a.path).name for a in task.outputs} == {*trace_pairs.FILES, "completion.json"}
    assert analysis["prompt"] in instructions(analysis)
    assert "without a predefined taxonomy" in instructions({"dimension": "discovery"})
    for name, criterion in FOCUSES.items():
        assert criterion in instructions({"dimension": "overall"})
        assert criterion in instructions({"dimension": name})
    assert "aspects object" not in instructions({"dimension": "tool_use"})


@pytest.mark.parametrize(
    "change",
    [
        {"max_pairs": True},
        {"max_input_chars": True},
        {"max_input_chars": 0},
        {"max_input_chars": 1.5},
        {"oversize_policy": "truncate"},
        {"sampling": "typo"},
        {"mode": "repeats"},
        {"concurrency": 0},
        {"dimension": "unknown"},
        {"ai_summary": True},
        {"output_dir": "/"},
        {"reference_use": "copy"},
        {"prompt": "unavailable offline"},
        {"judge": "arena", "prompt": " "},
    ],
)
def test_bad_options_fail_at_plan_time(cfg: dict, change: dict) -> None:
    with pytest.raises(ValueError):
        AnalyzeTracesStage().validate_config({"contract_version": 1, **cfg, **change})


def verdict(first: str | None, second: str | None, **overrides: object) -> SimpleNamespace:
    def value(label: str | None, a: int, b: int) -> dict:
        return {
            "verdict": f"[[{label}]]" if label else "unranked",
            "a_steps": [a],
            "b_steps": [b],
            "divergence": "First difference",
            "behavior": "Reuse <data>",
            "test": "Ablation",
        }

    return SimpleNamespace(
        judgement_gen_base=json.dumps({**value(first, 2, 4), **overrides}),
        judgement_base_gen=json.dumps(value(second, 4, 2)),
        verdict_gen_base=first,
        verdict_base_gen=second,
        reward=1,
    )


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("A>B", "B>A", "left"),
        ("B>A", "A>B", "right"),
        ("A=B", "A=B", "tie"),
        (None, None, "unranked"),
    ],
)
def test_preference_requires_both_orders(
    first: str | None, second: str | None, expected: str
) -> None:
    value = trace_judge.consensus(verdict(first, second), {2}, {4}, "discovery")
    assert value["preference"] == expected
    assert value["swapped_right_steps"] == [4]


def test_bad_evidence_and_order_bias_are_not_votes() -> None:
    def check(result: SimpleNamespace) -> str:
        return trace_judge.consensus(result, {2}, {4}, "tool_use")["status"]

    assert check(verdict("A>B", "A>B")) == "order_conflict"
    assert check(verdict("A>B", "B>A", a_steps=[4])) == "invalid_response"
    assert check(verdict("A>B", "B>A", b_steps=[True])) == "invalid_response"
    assert check(verdict("A>B", "B>A", verdict="[[A=B]]")) == "invalid_response"
    blank = verdict(None, None)
    for status in ("insufficient_evidence", "no_finding"):
        blank.judgement_gen_base = blank.judgement_base_gen = json.dumps({"verdict": status})
        assert check(blank) == status


def test_overall_validates_per_aspect_evidence() -> None:
    result = verdict("A>B", "B>A")
    for field, a, b in [("judgement_gen_base", 2, 4), ("judgement_base_gen", 4, 2)]:
        obj = json.loads(getattr(result, field))
        obj["aspects"] = dict.fromkeys(FOCUSES)
        obj["aspects"]["tool_use"] = {"a_steps": [a], "b_steps": [b], "observation": "Repeat"}
        setattr(result, field, json.dumps(obj))
    assert trace_judge.consensus(result, {2}, {4}, "overall")["aspects"]["tool_use"][
        "left_steps"
    ] == [2]
    result.judgement_base_gen = result.judgement_base_gen.replace("[4]", "[5]")
    assert trace_judge.consensus(result, {2}, {4}, "overall")["status"] == "invalid_response"


def test_join_verifies_provenance_and_preserves_opposing_findings(
    cfg: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRACE_JUDGE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "test")
    monkeypatch.setenv("TRACE_JUDGE_KEY", "PRIVATE")

    async def compare(config: dict, tmp: Path, paths: dict, pairs: list, records: list) -> None:
        dim = config["dimension"]
        for i in trace_pairs.sample_indices(pairs, config):
            pair = pairs[i]
            assert (
                pair[0].read(paths["baseline"])["_ng_task_index"]
                == pair[1].read(paths["candidate"])["_ng_task_index"]
            )
            result = verdict("A>B", "B>A") if dim == "tool_use" else verdict("B>A", "A>B")
            records[i]["reviews"][dim] = trace_judge.consensus(result, {2}, {4}, dim)

    async def synthesize(config: dict, facts: dict, examples: dict) -> dict:
        assert facts["matched"] == 5
        assert config["prompt"] == "Include counterexamples."
        assert len(examples) == 4 and "PRIVATE" not in json.dumps(examples)
        assert len({v["task"] for v in examples.values()}) == 2
        return trace_judge._validated_summary(
            json.dumps(
                {
                    "overview": "<script>",
                    "findings": [
                        {
                            "observation": "Specific",
                            "alternative": "Another",
                            "experiment": "Test",
                            "evidence": [next(iter(examples))],
                        }
                    ],
                }
            ),
            examples,
        )

    monkeypatch.setattr(trace_judge, "compare", compare)
    monkeypatch.setattr(trace_judge, "synthesize", synthesize)
    reports = []
    for dim in ("tool_use", "planning"):
        out = str(tmp_path / dim)
        reports.append(out)
        run(
            "compare",
            {**cfg, "dimension": dim, "output_dir": out, "max_pairs": 2, "judge": "arena"},
        )
    combined = run(
        "summarize",
        {
            "reports": reports,
            "output_dir": cfg["output_dir"],
            "ai_summary": True,
            "prompt": "Include counterexamples.",
        },
    )
    dims = combined["stats"]["dimensions"]
    assert dims["tool_use"]["preferences"] == {"left": 2}
    assert dims["planning"]["preferences"] == {"right": 2}
    assert dims["tool_use"]["status"]["not_sampled"] == 3
    html = (Path(cfg["output_dir"]) / "report.html").read_text()
    assert "&lt;script&gt;" in html and "&lt;data&gt;" in html and "PRIVATE" not in html
    assert 'href="#P' in html
    other = str(tmp_path / "other")
    run("compare", {**cfg, "mode": "checkpoints", "output_dir": other})
    with pytest.raises(ValueError, match="Different sources"):
        run("summarize", {"reports": [reports[0], other], "output_dir": str(tmp_path / "mixed")})


def test_summary_rejects_unknown_references() -> None:
    with pytest.raises(ValueError, match="citations"):
        trace_judge._validated_summary(
            json.dumps(
                {
                    "overview": "Overview",
                    "findings": [
                        {
                            "observation": "Observed",
                            "alternative": "Another",
                            "experiment": "Test",
                            "evidence": ["P9.ghost"],
                        }
                    ],
                }
            ),
            {"P1.tool_use": {}},
        )


def test_ranked_sampling_keeps_the_full_population(cfg: dict) -> None:
    from nvflow.integrations.nemo_gym.native_sharding import validate_analyzed_collection

    sources = {}
    for label, path in cfg["collections"].items():
        rollouts, _, checksum = validate_analyzed_collection(Path(path))
        sources[label], _ = trace_pairs.index_attempts(label, rollouts, checksum)
    pairs = trace_pairs.match(sources)
    assert len(pairs) == 5
    for method, size in (("outcome_change", 2), ("tool_gap", 1)):
        selection = trace_pairs.sample_indices(pairs, {"sampling": method, "max_pairs": size})
        assert len(selection) == size
        assert all(pairs[i][0].outcome != pairs[i][1].outcome for i in selection)
        if method == "tool_gap":
            assert pairs[selection[0]][1].metrics["obs_tool_calls_total"] == 7


def test_synthesis_sees_coverage_bias_before_making_recommendations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRACE_JUDGE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "test")
    monkeypatch.setenv("TRACE_JUDGE_KEY", "test")

    async def compare(config: dict, tmp: Path, paths: dict, pairs: list, records: list) -> None:
        for record in records:
            if record["outcome"] == "pass/pass":
                review = trace_judge.consensus(verdict("A>B", "B>A"), {2}, {4}, "tool_use")
                record["reviews"]["tool_use"] = {**review, "excerpted": True}
            else:
                record["reviews"]["tool_use"] = {"status": "input_too_large"}

    async def synthesize(config: dict, facts: dict, examples: dict) -> dict:
        dim = facts["dimensions"]["tool_use"]
        assert dim["completed_outcomes"] == {"pass/pass": 1}
        assert dim["sampled"] == 2 and dim["excerpted"] == 1
        assert len(examples) == 1 and next(iter(examples.values()))["excerpted"]
        return {"status": "complete", "overview": "Only full scores.", "findings": []}

    monkeypatch.setattr(trace_judge, "compare", compare)
    monkeypatch.setattr(trace_judge, "synthesize", synthesize)
    out = tmp_path / "out"
    run(
        "compare",
        {
            "mode": "models",
            "judge": "arena",
            "dimension": "tool_use",
            "ai_summary": True,
            "collections": {
                "baseline": bundle(tmp_path / "a", [row(0, 1), row(1, 1)]),
                "candidate": bundle(tmp_path / "b", [row(0, 1), row(1, 0.5)]),
            },
            "output_dir": str(out),
        },
    )
    html = (out / "report.html").read_text()
    assert "1/2 sampled pairs reviewed" in html and "pass/pass × 1" in html
    assert html.index("exceeded the input budget") < html.index("Only full scores.")


def test_failed_endpoint_does_not_cache_a_success(
    cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable(config: dict, tmp: Path, paths: dict, pairs: list, records: list) -> None:
        records[0]["reviews"]["overall"] = {"status": "judge_error"}

    monkeypatch.setattr(trace_judge, "compare", unavailable)
    monkeypatch.setenv("TRACE_JUDGE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("TRACE_JUDGE_MODEL", "test")
    monkeypatch.setenv("TRACE_JUDGE_KEY", "PRIVATE")
    with pytest.raises(RuntimeError, match="All Arena requests failed"):
        run("compare", {**cfg, "judge": "arena", "max_pairs": 1})
    assert not (Path(cfg["output_dir"]) / "completion.json").exists()


def test_preserve_unowned_files(cfg: dict) -> None:
    out = Path(cfg["output_dir"])
    out.mkdir()
    report = out / "report.html"
    report.write_text("Unrelated report")
    with pytest.raises(FileExistsError, match="fresh output_dir"):
        run("compare", cfg)
    assert report.read_text() == "Unrelated report"


def test_report_escapes_untrusted_evidence() -> None:
    pair = {
        "id": '"><script>',
        "left": {"line": "<img>", "outcome": "<svg>"},
        "right": {"line": 2, "outcome": "pass"},
        "candidate_success_line": "<script>",
        "reviews": {},
    }
    html = trace_report._example(pair, ("Reference", "Learner"))
    assert "<script>" not in html and "<img>" not in html and "<svg>" not in html
    assert "&lt;script&gt;" in html


def test_oversize_pair_only_excerpts_tool_results_and_preserves_swaps() -> None:
    def trajectory(n: int, value: str) -> str:
        return json.dumps(
            [
                {
                    "step_id": n,
                    "tool_calls": [{"arguments": {"query": "keep me"}}],
                    "observation": {"results": [{"content": value}, {"content": "short"}]},
                },
                {"step_id": n + 1, "message": "complete answer"},
            ]
        )

    a = trajectory(2, "start" + ('界\n"' * 5000) + "end")
    b = trajectory(9, "other" + "z" * 5000 + "last")
    result = trace_judge._compact_results(a, b, 2000)
    assert result is not None
    assert len(result[0]) + len(result[1]) <= 2000
    assert trace_judge._compact_results(b, a, 2000) == result[::-1]
    for raw, small in zip((a, b), result, strict=True):
        original, compact = json.loads(raw), json.loads(small)
        observed = compact[0]["observation"]["results"].pop(0)
        full = original[0]["observation"]["results"].pop(0)["content"]
        head, tail = observed["content"].split(" …[excerpt]… ")
        assert full.startswith(head) and full.endswith(tail)
        assert observed["omitted_chars"] == len(full) - len(head) - len(tail)
        assert original == compact
    assert trace_judge._compact_results(a, b, 10) is None
    assert trace_judge._compact_results('[{"message":"long"}]', "[]", 5) is None


def test_gym_partial_export_preserves_observable_tool_errors() -> None:
    conversion = {
        "status": "partial",
        "open_tool_calls": [],
        "reasons": ["unparsable_arguments", "encrypted_reasoning"],
    }
    call = SimpleNamespace(
        extra={"nemo_gym": {"raw_arguments": "[broken", "source_item_id": "PRIVATE"}}
    )
    step = SimpleNamespace(
        source="agent",
        extra=None,
        tool_calls=[call],
        model_dump=lambda **_: {
            "step_id": 2,
            "tool_calls": [{"function_name": "lookup", "arguments": {}}],
            "observation": {"results": [{"content": "invalid input"}]},
        },
    )
    trace = SimpleNamespace(extra={"nemo_gym": {"conversion": conversion}}, steps=[step])
    data, ids = trace_judge._visible_steps(trace)
    assert ids == {2}
    event = json.loads(data)[0]
    assert event["tool_calls"] == [{"function_name": "lookup", "unparsable_arguments": "[broken"}]
    assert event["observation"]["results"][0]["content"] == "invalid input"
    conversion["open_tool_calls"] = ["unfinished"]
    with pytest.raises(ValueError, match="Incomplete trace"):
        trace_judge._visible_steps(trace)
    conversion["open_tool_calls"] = []
    for reason in ("trailing_reasoning", "new_unknown_reason"):
        conversion["reasons"] = [reason]
        with pytest.raises(ValueError, match="Incomplete trace"):
            trace_judge._visible_steps(trace)
