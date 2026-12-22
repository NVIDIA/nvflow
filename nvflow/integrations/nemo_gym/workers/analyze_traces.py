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
"""Compare completed Gym collections or join dimension reports without changing source data."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

from nvflow.integrations.nemo_gym import trace_judge, trace_pairs, trace_report
from nvflow.integrations.nemo_gym.native_sharding import validate_analyzed_collection
from nvflow.integrations.nemo_gym.trace_pairs import FILES, METRICS
from nvflow.utils.trace_io import (
    artifact_hashes,
    check_separation,
    claim_output,
    digest,
)


def _completed(directory: Path) -> dict:
    marker = json.loads((directory / "completion.json").read_bytes())
    if marker != {"artifacts_sha256": artifact_hashes(directory, FILES)}:
        raise ValueError(f"Invalid comparison completion evidence in {directory}")
    return marker


def _join(roots: dict[str, Path]) -> tuple[dict, list[dict]]:
    combined: dict = {}
    records: list[dict] = []
    dimensions: dict = {}
    for path in roots.values():
        header = json.loads((path / "summary.json").read_bytes())
        if (
            header["operation"] != "compare"
            or header["version"] != 1
            or len(header["dimensions"]) != 1
        ):
            raise ValueError("Expected a v1 single-dimension comparison")
        if dimensions and header["study"] != combined:
            raise ValueError("Different sources, modes or reference policies")
        combined = header["study"]
        name, meta = next(iter(header["dimensions"].items()))
        if name in dimensions:
            raise ValueError(f"Duplicate comparison dimension {name}")
        with (path / "pairs.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        if any(
            row["id"] != f"P{i}" or row["reviews"].keys() != {name} for i, row in enumerate(rows, 1)
        ):
            raise ValueError("Unexpected pair identifiers or reviews")
        if not dimensions:
            records = rows
        else:
            for target, source in zip(records, rows, strict=True):
                if {k: v for k, v in target.items() if k != "reviews"} != {
                    k: v for k, v in source.items() if k != "reviews"
                }:
                    raise ValueError("Inconsistent matched attempts")
                target["reviews"][name] = source["reviews"][name]
        dimensions[name] = meta
    return {"study": combined, "dimensions": dimensions}, records


def _compare(config: dict, sources: dict, tmp: Path, judges: dict) -> tuple[dict, list[dict]]:
    attempts = {}
    coverage = {}
    for name, (path, marker, expected) in sources.items():
        rows, masked = trace_pairs.index_attempts(name, path, expected)
        attempts[name] = rows
        coverage[name] = {"completion": marker, "eligible": len(rows), "masked": masked}
    pairs = trace_pairs.match(attempts)
    records = trace_pairs.describe(pairs, attempts["candidate"])
    for counts in coverage.values():
        counts["unpaired"] = counts["eligible"] - len(pairs) * (
            2 if config["mode"] == "repeats" else 1
        )
    enabled = config.get("judge") == "arena"
    paths = {k: v[0] for k, v in sources.items()}
    name = config.get("dimension", "overall")
    for row in records:
        row["reviews"][name] = {"status": "not_sampled" if enabled else "offline"}
    if enabled and pairs:
        asyncio.run(trace_judge.compare(config, tmp, paths, pairs, records))
        statuses = {row["reviews"][name]["status"] for row in records}
        if statuses & {"judge_error", "invalid_response"} and not statuses & {
            "complete",
            "no_finding",
            "insufficient_evidence",
            "order_conflict",
        }:
            raise RuntimeError(
                "All Arena requests failed. Check the judge endpoint and JSON schema."
            )
    judges[name].update(
        {"sampling": config.get("sampling", "random"), "max_pairs": config.get("max_pairs", 50)}
    )
    if enabled:
        judges[name]["max_input_chars"] = config.get(
            "max_input_chars", trace_pairs.DEFAULT_INPUT_CHARS
        )
        judges[name]["oversize_policy"] = config.get("oversize_policy", "skip")
    return {
        "study": {
            "mode": config["mode"],
            "reference_use": config.get("reference_use", "analysis_only"),
            "collections": coverage,
        },
        "dimensions": judges,
    }, records


def _statistics(header: dict, rows: list[dict]) -> dict:
    dimensions = {}
    for name in header["dimensions"]:
        reviews = [r["reviews"][name] for r in rows]
        completed = [r for r in rows if r["reviews"][name]["status"] == "complete"]
        dimensions[name] = {
            "status": dict(Counter(item["status"] for item in reviews)),
            "sampled": sum(r["status"] not in ("not_sampled", "offline") for r in reviews),
            "completed_outcomes": dict(Counter(r["outcome"] for r in completed)),
            "excerpted": sum(bool(r["reviews"][name].get("excerpted")) for r in completed),
            "sampling": header["dimensions"][name]["sampling"],
            "aspect_coverage": dict(
                Counter(aspect for review in reviews for aspect in review.get("aspects", {}))
            ),
            "preferences": dict(
                Counter(item["preference"] for item in reviews if item["status"] == "complete")
            ),
        }
    deltas = {}
    for metric in METRICS:
        values = [
            r["right"]["metrics"][metric] - r["left"]["metrics"][metric]
            for r in rows
            if metric in r["right"]["metrics"] and metric in r["left"]["metrics"]
        ]
        deltas[metric] = {
            "reported": len(values),
            "mean": sum(values) / len(values) if values else None,
        }
    graded = [
        (r["left"]["reward"], r["right"]["reward"])
        for r in rows
        if r["left"].get("reward") is not None and r["right"].get("reward") is not None
    ]
    count = len(graded)
    failed = {
        r["task"]
        for r in rows
        if any(
            r[side]["source"] == "candidate" and r[side]["outcome"] == "fail"
            for side in ("left", "right")
        )
    }
    recovered = {
        r["task"] for r in rows if r["task"] in failed and r["candidate_success_line"] is not None
    }
    return {
        "mode": header["study"]["mode"],
        "reference_use": header["study"]["reference_use"],
        "matched": len(rows),
        "tasks": len({r["task"] for r in rows}),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "rewards": {
            "reported": count,
            "left_mean": sum(a for a, _ in graded) / count if count else None,
            "right_mean": sum(b for _, b in graded) / count if count else None,
            "mean_delta": sum(b - a for a, b in graded) / count if count else None,
        },
        "tasks_with_candidate_failure": len(failed),
        "also_passed": len(recovered),
        "dimensions": dimensions,
        "deltas": deltas,
    }


def _examples(rows: list[dict]) -> dict:
    """Bound synthesis inputs. Include opposing evidence and ties from each dimension."""
    groups: dict[tuple, deque] = defaultdict(deque)
    for row in rows:
        for name, review in row["reviews"].items():
            if review["status"] == "complete":
                groups[name, review["preference"], row["outcome"]].append((row, name, review))
    examples: dict[str, dict] = {}
    tasks: dict[str, str] = {}
    # Round robin across outcome, preference and dimension, within one synthesis request.
    remaining = 80_000
    while groups and remaining > 0:
        for key in list(groups):
            row, name, review = groups[key].popleft()
            if not groups[key]:
                del groups[key]
            ref = f"{row['id']}.{name}"
            left, right = row["left"]["metrics"], row["right"]["metrics"]
            example = {
                "task": tasks.setdefault(row["task"], f"T{len(tasks) + 1}"),
                "deltas": {k: right[k] - left[k] for k in METRICS if k in left and k in right},
                "outcome": row["outcome"],
                "rewards": [row["left"].get("reward"), row["right"].get("reward")],
                "excerpted": review.get("excerpted", False),
                "candidate_has_success": row["candidate_success_line"] is not None,
                "preference": review["preference"],
                "divergence": review["divergence"],
                "behavior": review["behavior"],
                "test": review["test"],
            }
            if review.get("aspects"):
                example["aspects"] = {k: v["observation"] for k, v in review["aspects"].items()}
            size = len(json.dumps({ref: example}, ensure_ascii=False))
            if size > remaining:
                return examples
            examples[ref] = example
            remaining -= size
    return examples


def run(operation: str, config: dict) -> dict:
    """Validate all inputs before inference and publish completion last."""
    if operation == "compare":
        trace_pairs.validate_options(config)
        roots = {label: Path(path).resolve() for label, path in config["collections"].items()}
    elif operation == "summarize":
        trace_pairs.validate_summary(config)
        roots = {str(i): Path(path).resolve() for i, path in enumerate(config["reports"])}
    else:
        raise ValueError("Unknown comparison operation")
    output = Path(config["output_dir"]).resolve()
    check_separation([*roots.values(), output])
    output.mkdir(parents=True, exist_ok=True)
    with claim_output(output), TemporaryDirectory(dir=output) as directory:
        tmp = Path(directory)

        def validate() -> dict:
            if operation == "compare":
                return {k: validate_analyzed_collection(root) for k, root in roots.items()}
            return {k: _completed(root) for k, root in roots.items()}

        sources = validate()
        judges = (
            {config.get("dimension", "overall"): trace_judge.identity(config)}
            if operation == "compare"
            else {}
        )
        synthesis = {"reports": True, "ai_summary": config.get("ai_summary", False)}
        prompt = config.get("summary_prompt") if operation == "compare" else config.get("prompt")
        if prompt:
            synthesis["prompt"] = prompt
        judge = trace_judge.identity(synthesis)
        identity = digest(
            [
                2,  # Include partial credit and distinguish excerpted reviews in cached reports.
                operation,
                config,
                judge,
                judges,
                {k: v[1] for k, v in sources.items()} if operation == "compare" else sources,
            ]
        )
        if (output / "completion.json").exists():
            _completed(output)
            previous = json.loads((output / "summary.json").read_bytes())
            if previous.get("identity") != identity:
                raise FileExistsError("Choose a fresh output_dir for changed inputs or settings")
            return previous
        if any((output / name).exists() or (output / name).is_symlink() for name in FILES):
            raise FileExistsError(
                "Found artifacts without completion evidence. Use a fresh output_dir"
            )
        if operation == "compare":
            header, rows = _compare(config, sources, tmp, judges)
        else:
            header, rows = _join(roots)
        stats = _statistics(header, rows)
        summary = {
            "version": 1,
            "operation": operation,
            "identity": identity,
            "summary_judge": judge,
            **header,
            "stats": stats,
        }
        if config.get("ai_summary"):
            if validate() != sources:
                raise ValueError("Comparison changed before synthesis")
            examples = _examples(rows)
            summary["synthesis"] = asyncio.run(trace_judge.synthesize(synthesis, stats, examples))
            summary["synthesis"]["example_keys"] = list(examples)
            summary["synthesis"]["example_tasks"] = len({v["task"] for v in examples.values()})
        if validate() != sources:
            raise ValueError("Inputs changed during trace comparison")
        with (tmp / "pairs.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        (tmp / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (tmp / "report.html").write_text(trace_report.render(summary, rows), encoding="utf-8")
        marker = {"artifacts_sha256": artifact_hashes(tmp, FILES)}
        (tmp / "completion.json").write_text(json.dumps(marker, sort_keys=True) + "\n")
        if any(
            (output / name).is_symlink() or (output / name).exists()
            for name in (*FILES, "completion.json")
        ):
            raise FileExistsError("Analysis artifacts appeared during processing")
        for filename in (*FILES, "completion.json"):
            os.replace(tmp / filename, output / filename)
        return summary


def main() -> None:
    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", required=True, choices=("compare", "summarize"))
    parser.add_argument("--options", required=True, type=json.loads)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    run(args.operation, args.options)


if __name__ == "__main__":
    main()
