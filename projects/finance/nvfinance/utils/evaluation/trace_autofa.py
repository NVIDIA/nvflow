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
"""Optional public AutoFA detectors for agent-visible finance events."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, distribution

from nvfinance.utils.evaluation.trace_summary import judge_settings

AUTOFA_COMMIT = "06590648525424c824ce65e0e93b843695dd0d4c"


def _require_autofa() -> None:
    try:
        metadata = distribution("autofa").read_text("direct_url.json")
    except PackageNotFoundError:
        metadata = None
    if json.loads(metadata or "{}").get("vcs_info", {}).get("commit_id") != AUTOFA_COMMIT:
        raise ValueError(
            "Semantic checks require a separate worker installation of "
            f"git+https://github.com/NVIDIA/AutoFA.git@{AUTOFA_COMMIT}"
        )


def _events(record: dict) -> tuple[list[dict], list[str]]:
    """Provide ordered trace evidence and a local index of source positions."""
    request = record["responses_create_params"]
    events: list[dict] = []
    sources: list[str] = []

    def add(source: str, role: str, value: object) -> None:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if text.strip():
            events.append(
                {"event_ref": {"event_idx": len(events), "role": role}, "parts": [{"text": text}]}
            )
            sources.append(source)

    for field in ("instructions", "tools", "tool_choice"):
        if request.get(field):
            add(field, "system", {field: request[field]})
    inputs = request["input"]
    if isinstance(inputs, str):
        inputs = [inputs]
    for side, items in (("input", inputs), ("output", record["response"]["output"])):
        for index, item in enumerate(items, 1):
            source = f"{side}:{index}"
            default = "user" if side == "input" else "assistant"
            if isinstance(item, str):
                add(source, default, item)
                continue
            if not isinstance(item, dict):
                continue
            kind = item.get("type", "message")
            if kind in ("function_call", "function_call_output"):
                fields = ("type", "call_id", "name", "arguments", "output")
                role = "tool" if kind == "function_call_output" else "assistant"
                add(source, role, {k: item[k] for k in fields if k in item})
            elif kind in ("message", "reasoning", "input_text", "output_text"):
                role = item.get("role", default)
                if role not in ("user", "assistant", "system", "developer", "tool"):
                    continue
                content = item.get("content") or item.get("summary") or item.get("text")
                if isinstance(content, list):
                    content = "\n".join(
                        part["text"]
                        for part in content
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
                if isinstance(content, str):
                    add(source, role, content)
    return events, sources


class AutoFAJudge:
    """Judge only explicitly selected checks. Keep model text out of report artifacts."""

    def __init__(self, labels: dict[str, str]):
        _require_autofa()
        from autofa.detectors.detector import Detector, resolve_leaf
        from autofa.detectors.rubric import DetectorRubric
        from autofa.taxonomy.providers import OpenAIProvider
        from autofa.taxonomy.schema import load_taxonomy

        url, model, key = judge_settings()
        provider = OpenAIProvider(endpoint=url, model=model, api_key=key, supports_images=False)
        taxonomy = load_taxonomy()
        self.labels = labels
        self.detectors = {}
        for code in labels:
            rubric = DetectorRubric.from_taxonomy(taxonomy, resolve_leaf(taxonomy, code))
            if rubric.evidence_scope != "trace_only":
                raise ValueError(f"{code} requires outcome evidence")
            self.detectors[code] = Detector(taxonomy, provider, rubric)
        config = json.dumps([url, model, taxonomy.content_sha256])
        self.revision = f"autofa-{AUTOFA_COMMIT}/" + hashlib.sha256(config.encode()).hexdigest()

    def analyze(self, record: dict) -> dict:
        events, sources = _events(record)
        if not any(source.startswith("output:") for source in sources):
            return {
                name: {"verdict": "insufficient_evidence", "event_ids": []}
                for name in self.detectors
            }
        incident = {
            "id": hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest(),
            "evidence": [
                {"kind": "bounded_ordered_trace_digest", "observation": {"ordered_trace": events}}
            ],
        }
        findings = {}
        for code, detector in self.detectors.items():
            try:
                result = detector.detect(incident, max_serialized_characters=120_000)
                refs = []
                for citation in result.citations:
                    index = citation.get("event_ref")
                    if type(index) is not int or not 0 <= index < len(sources):
                        raise ValueError("Invalid event reference")
                    refs.append(sources[index])
                if result.verdict == "observed" and not refs:
                    raise ValueError("Missing evidence")
                item = {"verdict": result.verdict, "event_ids": list(dict.fromkeys(refs))}
                if result.verdict == "observed":
                    item["reason"] = self.labels[code]
                findings[code] = item
            except (ValueError, RuntimeError, OSError):
                # Responses and provider exceptions may contain sensitive evidence.
                findings[code] = {
                    "verdict": "error",
                    "event_ids": [],
                    "reason": "Judge request or evidence validation failed.",
                }
        return findings
