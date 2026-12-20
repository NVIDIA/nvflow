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
"""Analyze completed Gym collections using built-in or worker-installed checks."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import signal
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib.metadata import entry_points
from pathlib import Path, PurePath, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, TextIO

from nvfinance.utils.evaluation import trace_checks, trace_summary
from nvflow.integrations.nemo_gym.native_contract import NativeGymOutputLayout
from nvflow.integrations.nemo_gym.native_sharding import validate_rollout_completion

VERDICTS = ("observed", "not_observed", "insufficient_evidence", "error")
ARTIFACTS = ("assessments.jsonl", "summary.json", "report.html")
METRICS = (
    "obs_tool_calls_total",
    "obs_tool_err_model_total",
    "obs_tool_err_external",
    "obs_tool_err_budget_limit",
    "obs_agent_input_tokens",
    "obs_agent_output_tokens",
    "obs_agent_reasoning_tokens",
    "obs_retrieval_input_tokens",
    "obs_retrieval_output_tokens",
    "obs_retrieval_reasoning_tokens",
)


def validate_options(config: dict[str, Any]) -> None:
    """Validate target paths and analyzer options without inspecting the filesystem."""
    if config.get("ai_summary") not in (None, "en", "zh"):
        raise ValueError("ai_summary must be en or zh when enabled")
    sources = config.get("collections")
    if not isinstance(sources, dict) or set(sources) not in (
        {"baseline"},
        {"baseline", "candidate"},
    ):
        raise ValueError("collections requires baseline and optionally candidate")
    paths = [*sources.values(), config.get("output_dir")]
    if any(
        not isinstance(p, str)
        or not PurePosixPath(p).is_absolute()
        or ".." in PurePosixPath(p).parts
        for p in paths
    ):
        raise ValueError("collections and output_dir must be absolute target paths without '..'")
    _check_separation([PurePosixPath(path) for path in paths])
    if not isinstance(config.get("analyzer"), str) or not re.fullmatch(
        r"[a-z][a-z0-9_-]*", config["analyzer"]
    ):
        raise ValueError("analyzer must name the built-in or an installed trace analyzer")
    checks = config.get("checks")
    if (
        not isinstance(checks, dict)
        or not checks
        or not all(
            isinstance(key, str)
            and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", key)
            and isinstance(options, dict)
            for key, options in checks.items()
        )
    ):
        raise ValueError("checks must map each selected check to its options")
    if config["analyzer"] == "builtin":
        trace_checks.validate_checks(checks)


def _check_separation(roots: list[PurePath]) -> None:
    if any(
        a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[:i]
    ):
        raise ValueError("collections and output_dir must be separate directories")


def _digest(value: object) -> str:
    data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _load(name: str, checks: dict) -> Any:
    if name == "builtin":
        return trace_checks.BuiltinAnalyzer(checks)
    providers = list(entry_points(group="nvfinance.trace_analyzers", name=name))
    if len(providers) != 1:
        raise ValueError(f"Expected one installed {name!r} trace analyzer, found {len(providers)}")
    provider = providers[0].load()(checks)
    revision = getattr(provider, "revision", None)
    if getattr(provider, "protocol", None) != 1 or not isinstance(revision, str) or not revision:
        raise ValueError("Expected a versioned trace analyzer with protocol 1")
    return provider


def _validate(root: Path) -> tuple[Path, str, str]:
    layout = NativeGymOutputLayout.collection(root)
    files = layout.analyzed_artifacts
    record = json.loads(Path(files.completion).read_bytes())
    names = record.get("artifacts_sha256") or {}
    if "nvflow_metrics" not in names:
        raise ValueError("Missing metrics completion evidence")
    evidence = validate_rollout_completion(
        files.materialized_inputs,
        files.rollouts,
        files.completion,
        artifacts=layout.resolve_analyzed_artifacts(names),
    )
    if evidence.as_json_dict() != record:
        raise ValueError("Source changed during validation")
    return Path(files.rollouts), _digest(record), evidence.successes_sha256


def _assess(row: dict, provider: Any, checks: dict) -> tuple[str, dict]:
    # Pass only the agent-visible request and events. Grading and usage stay outside the judge.
    request = row.get("responses_create_params")
    response = row.get("response")
    if (
        not isinstance(request, dict)
        or not isinstance(request.get("input"), list | str)
        or not isinstance(response, dict)
        or not isinstance(response.get("output"), list)
    ):
        raise ValueError("Expected a completed Gym request and response")

    visible = {
        k: request[k] for k in ("input", "instructions", "tools", "tool_choice") if k in request
    }
    key = _digest([row["_ng_task_index"], row["_ng_rollout_index"], visible])
    trace = {"responses_create_params": visible, "response": {"output": response["output"]}}
    result = provider.analyze(trace)
    if not isinstance(result, dict) or result.keys() != checks.keys():
        raise ValueError("Analyzer returned a different set of checks")
    findings = {}
    for name, item in result.items():
        if not isinstance(item, dict):
            raise ValueError(f"Expected an assessment object for {name}")
        verdict = item.get("verdict")
        events = item.get("event_ids")
        if (
            verdict not in VERDICTS
            or not isinstance(events, list)
            or not all(isinstance(e, str) and e for e in events)
            or (verdict == "observed" and not events)
        ):
            raise ValueError(f"Invalid analyzer assessment or missing evidence for {name}")
        findings[name] = {"verdict": verdict, "event_ids": events}
        # Providers may supply a short, non-sensitive explanation, never raw judge output.
        reason = item.get("reason")
        if reason is not None:
            if not isinstance(reason, str) or not 0 < len(reason) <= 500:
                raise ValueError("Expected a brief explanation")
            findings[name]["reason"] = reason
    return key, findings


def _analyze(
    source: tuple[Path, str, str],
    label: str,
    provider: Any,
    checks: dict,
    stream: TextIO,
    *,
    summarize: bool = False,
) -> tuple[dict, dict]:
    path, marker, expected = source
    metrics = METRICS + trace_summary.ERROR_COUNTS if summarize else METRICS
    totals: Counter = Counter()
    counts: Counter = Counter()
    rates: dict[str, Counter[str]] = {name: Counter() for name in checks}
    keys: dict[str, dict] = {}
    examples: list[dict] = []
    digest = hashlib.sha256()
    masked = 0
    with path.open("rb") as rows:
        for index, line in enumerate(rows, 1):
            digest.update(line)
            row = json.loads(line)
            instance = row.get("instance_config")
            if row.get("mask_sample") or (
                isinstance(instance, dict) and instance.get("mask_sample")
            ):
                masked += 1
                continue
            key, findings = _assess(row, provider, checks)
            if key in keys:
                raise ValueError(f"{label} contains duplicate attempts")
            for name, item in findings.items():
                rates[name][item["verdict"]] += 1
                if item["verdict"] != "not_observed" and len(examples) < 10:
                    examples.append({"line": index, "check": name, **item})
            usage = {}
            for name in metrics:
                value = row.get(name)
                if value is not None:
                    # Some JSON exporters serialize whole counts as floats.
                    if isinstance(value, float) and value.is_integer():
                        value = int(value)
                    if type(value) is not int or value < 0:
                        raise ValueError(f"Invalid {name} at {label} line {index}")
                    totals[name] += value
                    counts[name] += 1
                usage[name] = value
            keys[key] = {
                "verdicts": {name: item["verdict"] for name, item in findings.items()},
                "metrics": usage,
            }
            if summarize:
                keys[key]["line"] = index
                keys[key]["repeat_tools"] = trace_summary.repeated_tools(
                    row, findings, positional=isinstance(provider, trace_checks.BuiltinAnalyzer)
                )
            record = {
                "collection": label,
                "line": index,
                "pair_key": key,
                "checks": findings,
                "metrics": usage,
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    if digest.hexdigest() != expected:
        raise ValueError("Source changed during analysis")
    summary = {
        "source_completion": marker,
        "examples": examples,
        "assessed": len(keys),
        "masked": masked,
        "metrics": {
            name: {
                "reported": counts[name],
                "mean": (totals[name] / counts[name] if counts[name] else None),
            }
            for name in metrics
        },
        "checks": {name: {v: count[v] for v in VERDICTS} for name, count in rates.items()},
    }
    return summary, keys


def _compare(left: dict, right: dict, checks: dict, metrics: tuple[str, ...] = METRICS) -> dict:
    matched = left.keys() & right.keys()
    result: dict[str, Any] = {
        "matched": len(matched),
        "baseline_only": len(left) - len(matched),
        "candidate_only": len(right) - len(matched),
        "checks": {},
    }
    for name in checks:
        pairs = Counter(
            trace_summary.TRANSITIONS.get((left[k]["verdicts"][name], right[k]["verdicts"][name]))
            for k in matched
        )
        result["checks"][name] = {
            "assessable": len(matched) - pairs[None],
            "new_hits": pairs["new"],
            "resolved_hits": pairs["resolved"],
        }
    result["metrics"] = {}
    for name in metrics:
        deltas = [
            right[k]["metrics"][name] - left[k]["metrics"][name]
            for k in matched
            if left[k]["metrics"][name] is not None and right[k]["metrics"][name] is not None
        ]
        result["metrics"][name] = {
            "reported_pairs": len(deltas),
            "mean_delta": sum(deltas) / len(deltas) if deltas else None,
        }
    return result


def _report(summary: dict) -> str:
    lines = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finance trace review</title>
<style>
body{font:16px/1.55 system-ui;max-width:980px;margin:3% auto;padding:0 1rem;color:#193437}
h1,h2{letter-spacing:-.03em} h2{margin-top:2rem;border-top:3px solid #13766b;padding-top:.7rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.5rem;border-bottom:1px solid #d1dfde;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#eaf4f0}
section{overflow-x:auto}code{overflow-wrap:anywhere;font-size:.9em}
summary{cursor:pointer;color:#006356}li{margin:.6rem 0}
</style><h1>Finance trace review</h1>
<p>Findings describe saved behavior. A hit alone does not establish why a task failed.</p>"""
    ]
    if "ai_summary" in summary:
        lines.append(trace_summary.render(summary["ai_summary"]))
    if "comparison" in summary:
        diff = summary["comparison"]
        lines.append(
            f"<h2>Matched attempts</h2><p>{diff['matched']} matched · "
            f"{diff['baseline_only']} baseline only · {diff['candidate_only']} candidate only</p>"
            "<section><table><tr><th>Check</th><th>Assessable pairs</th>"
            "<th>New hits</th><th>Resolved hits</th></tr>"
        )
        for name, values in diff["checks"].items():
            lines.append(
                f"<tr><td>{html.escape(name)}</td><td>{values['assessable']}</td>"
                f"<td>{values['new_hits']}</td><td>{values['resolved_hits']}</td></tr>"
            )
        lines.append(
            "</table></section><h3>Candidate minus baseline</h3>"
            "<section><table><tr><th>Metric</th><th>Mean change</th><th>Reported pairs</th></tr>"
        )
        for name, values in diff["metrics"].items():
            delta = "—" if values["mean_delta"] is None else f"{values['mean_delta']:+.2f}"
            lines.append(
                f"<tr><td>{name}</td><td>{delta}</td><td>{values['reported_pairs']}</td></tr>"
            )
        lines.append("</table></section>")
    for label, run in summary["collections"].items():
        lines.append(
            f"<h2>{html.escape(label.title())}</h2><p>{run['assessed']} assessed · {run['masked']} masked</p>"
            "<section><table><tr><th>Check</th><th>Observed</th><th>Not observed</th>"
            "<th>Insufficient</th><th>Error</th></tr>"
        )
        for name, results in run["checks"].items():
            lines.append(
                f"<tr><td>{html.escape(name)}</td>"
                + "".join(f"<td>{results[v]}</td>" for v in VERDICTS)
                + "</tr>"
            )
        lines.append("</table></section>")
        if run["examples"]:
            lines.append("<h3>Review examples</h3><ol>")
            for example in run["examples"]:
                reason = html.escape(example.get("reason", ""))
                events = html.escape(", ".join(example["event_ids"]))
                lines.append(
                    f"<li><b>Line {example['line']} · {html.escape(example['check'])} · "
                    f"{example['verdict']}</b> {reason}<br><code>{events}</code></li>"
                )
            lines.append("</ol>")
        lines.append(
            "<details><summary>Usage and coverage</summary><section><table>"
            "<tr><th>Metric</th><th>Mean</th><th>Reported</th></tr>"
        )
        for name, metric in run["metrics"].items():
            mean = "—" if metric["mean"] is None else f"{metric['mean']:.2f}"
            lines.append(
                f"<tr><td>{name}</td><td>{mean}</td><td>{metric['reported']}/{run['assessed']}</td></tr>"
            )
        lines.append("</table></section></details>")
    lines.append(
        '<p>See <a href="assessments.jsonl">assessments.jsonl</a> for all source lines and cited events.</p>'
        f"<p>Analyzer revision <code>{html.escape(summary['revision'])}</code></p></html>"
    )
    return "\n".join(lines)


@contextmanager
def _claim_output(output: Path) -> Iterator[None]:
    """Use atomic directory creation on shared mounts without advisory file locks."""
    claim = output / ".analysis-in-progress"
    with ExitStack() as cleanup:
        # Defer termination between creating the claim and registering its cleanup.
        previous = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            if hasattr(signal, "pthread_sigmask")
            else None
        )
        try:
            claim.mkdir()
            cleanup.callback(claim.rmdir)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Analysis already claimed {output}. Check for an active writer."
            ) from exc
        finally:
            if previous is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        yield


def _artifact_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for name in ARTIFACTS:
        with (directory / name).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def _completed_summary(output: Path, identity: dict, markers: dict[str, str]) -> dict:
    """Reuse only a verified report of the same inputs, analyzer revision and checks."""
    completion = json.loads((output / "completion.json").read_bytes())
    if completion != {"artifacts_sha256": _artifact_hashes(output)}:
        raise ValueError(f"Trace analysis artifacts do not match completion evidence in {output}")
    previous = json.loads((output / "summary.json").read_bytes())
    recorded = {k: v["source_completion"] for k, v in previous["collections"].items()}
    if recorded != markers or any(previous.get(k) != v for k, v in identity.items()):
        raise FileExistsError(f"Different analysis in {output}. Use a fresh output_dir.")
    return previous


def analyze_traces(
    collections: dict[str, str],
    output_dir: Path,
    analyzer: str,
    checks: dict,
    ai_summary: str | None = None,
) -> dict:
    """Publish assessments and a report, with completion evidence written last."""
    validate_options(
        {
            "collections": collections,
            "output_dir": str(output_dir),
            "analyzer": analyzer,
            "checks": checks,
            "ai_summary": ai_summary,
        }
    )
    roots = {k: Path(v).resolve() for k, v in collections.items()}
    output = output_dir.resolve()
    _check_separation([*roots.values(), output])
    output.mkdir(parents=True, exist_ok=True)
    with _claim_output(output), TemporaryDirectory(dir=output) as directory:
        sources = {k: _validate(p) for k, p in roots.items()}
        provider = _load(analyzer, checks)
        synthesis = trace_summary.Synthesizer(ai_summary) if ai_summary else None
        labels = getattr(provider, "labels", None) if synthesis else None
        titles = dict(labels) if isinstance(labels, dict) else {}
        identity: dict[str, Any] = {
            "protocol": 1,
            "analyzer": analyzer,
            "revision": provider.revision,
            "checks_sha256": _digest(checks),
            "summary_config": synthesis.identity if synthesis else None,
        }
        if (output / "completion.json").exists():
            markers = {label: marker for label, (_, marker, _) in sources.items()}
            return _completed_summary(output, identity, markers)
        summary: dict[str, Any] = {**identity, "collections": {}}
        tmp = Path(directory)
        keys = {}
        with (tmp / "assessments.jsonl").open("w", encoding="utf-8") as stream:
            for label, source in sources.items():
                summary["collections"][label], keys[label] = _analyze(
                    source, label, provider, checks, stream, summarize=synthesis is not None
                )
        if any(_validate(roots[label]) != source for label, source in sources.items()):
            raise ValueError("Source changed during analysis")
        if "candidate" in keys:
            metrics = tuple(summary["collections"]["baseline"]["metrics"])
            summary["comparison"] = _compare(keys["baseline"], keys["candidate"], checks, metrics)
        if synthesis:
            summary["ai_summary"] = synthesis.generate(summary, keys, titles)
            if any(_validate(roots[label]) != source for label, source in sources.items()):
                raise ValueError("Source changed during synthesis")
        (tmp / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (tmp / "report.html").write_text(_report(summary), encoding="utf-8")
        hashes = _artifact_hashes(tmp)
        (tmp / "completion.json").write_text(
            json.dumps({"artifacts_sha256": hashes}, sort_keys=True) + "\n"
        )
        for name in [*hashes, "completion.json"]:
            os.replace(tmp / name, output / name)
    return summary


def main() -> None:
    def terminate(signum: int, _frame: object) -> None:
        # Unwind the temporary directory and claim contexts on scheduler cancellation.
        raise SystemExit(128 + signum)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collections", required=True, type=json.loads)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--checks", required=True, type=json.loads)
    parser.add_argument("--ai_summary", choices=("en", "zh"))
    args = parser.parse_args()
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        analyze_traces(**vars(args))
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
