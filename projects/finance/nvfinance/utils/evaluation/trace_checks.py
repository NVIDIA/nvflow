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
"""Finance checks over native Gym Responses API records."""

from __future__ import annotations

import json
from collections import defaultdict

JUDGE_CHECKS = {
    "OWN-IF": "Instruction following failure",
    "CTX-ST": "State tracking failure",
    "TOOL-FN": "Tool feedback neglect",
}


def validate_checks(checks: dict) -> None:
    """Reject unsupported checks before planning or contacting a judge."""
    for name, options in checks.items():
        if name == "repeated_tool":
            minimum = options.get("min_calls", 2)
            if options.keys() - {"min_calls"} or type(minimum) is not int or minimum < 2:
                raise ValueError("repeated_tool accepts only integer min_calls >= 2")
        elif name not in JUDGE_CHECKS or options:
            raise ValueError(f"Unsupported built-in check or options for {name}")


def _decode(value: object) -> object:
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _failed(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower().startswith("error:")
    if isinstance(value, dict):
        return bool(
            value.get("error")
            or value.get("is_error")
            or value.get("success") is False
            or value.get("status") in ("failed", "error")
            or ("results" in value and _failed(_decode(value["results"])))
        )
    return False


def _repeated(output: list, minimum: int) -> dict:
    """Count completed serial calls by tool, parsed arguments and returned value."""
    pending: dict[str, tuple[int, dict]] = {}
    used: set[str] = set()
    groups: dict[str, list[str]] = defaultdict(list)
    parallel = False
    incomplete = not output
    for index, item in enumerate(output, 1):
        if not isinstance(item, dict):
            incomplete = True
            continue
        kind = item.get("type")
        if kind not in ("function_call", "function_call_output"):
            continue
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            return {"verdict": "insufficient_evidence", "event_ids": []}
        if kind == "function_call":
            if call_id in used:
                return {"verdict": "insufficient_evidence", "event_ids": []}
            used.add(call_id)
            # Calls issued before prior results have arrived may be one parallel batch.
            parallel = bool(pending)
            pending[call_id] = (index, item)
            continue

        if call_id not in pending:
            return {"verdict": "insufficient_evidence", "event_ids": []}
        start, call = pending.pop(call_id)
        name = call.get("name")
        if parallel or name in ("submit_final_result", "final_answer"):
            continue
        args = _decode(call.get("arguments"))
        result = _decode(item.get("output"))
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(args, dict)
            or result is None
            or call.get("status") == "incomplete"
            or item.get("status") == "incomplete"
        ):
            incomplete = True
            continue
        if _failed(call) or _failed(item) or _failed(result):
            continue
        signature = json.dumps([name, args, result], sort_keys=True, separators=(",", ":"))
        evidence = groups[signature]
        if len(evidence) < 2 * minimum:
            evidence.extend((f"output:{start}", f"output:{index}"))

    citations = [ref for group in groups.values() if len(group) == 2 * minimum for ref in group]
    if citations:
        return {
            "verdict": "observed",
            "event_ids": citations,
            "reason": f"Matching arguments and results on at least {minimum} serial calls to the same tool.",
        }
    if pending or incomplete:
        return {"verdict": "insufficient_evidence", "event_ids": []}
    return {"verdict": "not_observed", "event_ids": []}


class BuiltinAnalyzer:
    """Run local checks and load optional semantic detectors only when selected."""

    protocol = 1
    revision = "finance-builtin-1"

    def __init__(self, checks: dict):
        validate_checks(checks)
        repeat = checks.get("repeated_tool")
        self.minimum = repeat.get("min_calls", 2) if repeat is not None else None
        self.labels = {code: JUDGE_CHECKS[code] for code in checks if code in JUDGE_CHECKS}
        self.judge = None
        if self.labels:
            from nvfinance.utils.evaluation.trace_autofa import AutoFAJudge

            self.judge = AutoFAJudge(self.labels)
            self.revision += "/" + self.judge.revision

    def analyze(self, record: dict) -> dict:
        result = {}
        if self.minimum is not None:
            result["repeated_tool"] = _repeated(record["response"]["output"], self.minimum)
        if self.judge is not None:
            result.update(self.judge.analyze(record))
        return result
