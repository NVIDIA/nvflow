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

"""Rubric script checks, run on every authored task before any model checks it.

Checked per criterion: the opener ("The response should"), no semicolon, no banned verb as the criterion's own
verb, "avoid" wording matching the avoid kind, the kind, the evidence pages and needs_visual. Checked per
rubric: its size, the number of avoid criteria and the number of checked numbers (tolerances excluded).
A banned verb is flagged only as the criterion's verb ("The response should reconcile ..."), so a document's
"anchor bolt", "door frame" or "tie rod" does not fail a rubric.
"""

import re

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
TOLERANCE = re.compile(r"\(acceptable range:[^)]*\)")
OPENER = "The response should"
AVOID = "The response should avoid"
BANNED_VERB = re.compile(
    r"^The response should (?:not |also |correctly |avoid )*"
    r"(reconcil\w*|reproduc\w*|tie[sd]?|tying|anchor\w*|fram(?:e|es|ed|ing))\b",
    re.I,
)
KINDS = ("explicit", "implicit", "avoid")
DEFAULTS = {
    "min_criteria": 3,
    "max_criteria": 20,
    "max_avoid": 4,
    "max_checked_numbers": 60,
    "max_page_count": None,
}


def checked_numbers(criteria):
    """Numbers the rubric checks. Numbers inside "(acceptable range: ...)" are tolerances, not checks."""
    return sum(
        len(NUMBER.findall(TOLERANCE.sub("", str(c.get("criterion", ""))))) for c in criteria
    )


def shape(task):
    criteria = task.get("criteria") or []
    return {
        "criteria": len(criteria),
        "checked_numbers": checked_numbers(criteria),
        **{kind: sum(c.get("kind") == kind for c in criteria) for kind in KINDS},
    }


def validate_task(task, limits=None):
    """Problems of one authored task, as short strings the author can act on. Empty means it passes."""
    limits = {**DEFAULTS, **(limits or {})}
    problems = []
    if not isinstance(task.get("request"), str) or not task["request"].strip():
        problems.append("empty request")
    criteria = task.get("criteria")
    if not isinstance(criteria, list) or not all(isinstance(c, dict) for c in criteria):
        return problems + ["criteria is not a list of objects"]
    if not limits["min_criteria"] <= len(criteria) <= limits["max_criteria"]:
        problems.append(
            f"{len(criteria)} criteria; the rubric must have "
            f"{limits['min_criteria']} to {limits['max_criteria']}"
        )
    avoid = 0
    for number, criterion in enumerate(criteria, 1):
        text = criterion.get("criterion")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{number}: empty criterion")
            continue
        text = text.strip()
        if not text.startswith(OPENER):
            problems.append(f"{number}: opener")
        if ";" in text:
            problems.append(f"{number}: semicolon")
        if BANNED_VERB.search(text):
            problems.append(f"{number}: banned verb")
        is_avoid = text.startswith(AVOID)
        avoid += is_avoid
        kind = criterion.get("kind")
        if kind not in KINDS:
            problems.append(f"{number}: kind must be explicit, implicit or avoid")
        elif is_avoid != (kind == "avoid"):
            problems.append(f'{number}: kind mismatch (only avoid criteria start "{AVOID}")')
        pages = criterion.get("evidence_pages")
        if (
            not isinstance(pages, list)
            or not pages
            or any(type(page) is not int or page < 1 for page in pages)
        ):
            problems.append(f"{number}: evidence_pages must list 1-based PDF positions")
        elif limits["max_page_count"] and max(pages) > limits["max_page_count"]:
            problems.append(
                f"{number}: evidence page beyond the document's {limits['max_page_count']} pages"
            )
        if type(criterion.get("needs_visual")) is not bool:
            problems.append(f"{number}: needs_visual must be true or false")
    if avoid > limits["max_avoid"]:
        problems.append(f"{avoid} avoid criteria; the limit is {limits['max_avoid']}")
    count = checked_numbers(criteria)
    if count > limits["max_checked_numbers"]:
        problems.append(
            f"the rubric checks {count} numbers; the limit is {limits['max_checked_numbers']}, "
            "so drop checks (do not merge them)"
        )
    return problems


def validate_tasks(tasks, limits=None, plans=None):
    """{1-based task number: problems} for the tasks that fail. `plans` is the per-task rubric plan, when one was drawn:
    a rubric more than two criteria away from its planned size (a quarter, for large plans) is a problem."""
    found = {number: validate_task(task, limits) for number, task in enumerate(tasks, 1)}
    for number, task in enumerate(tasks, 1):
        if plans and number <= len(plans) and isinstance(task.get("criteria"), list):
            planned, written = plans[number - 1]["criteria"], len(task["criteria"])
            if abs(written - planned) > max(2, round(planned / 4)):
                found[number].append(f"{written} criteria; the plan asks for about {planned}")
    return {number: problems for number, problems in found.items() if problems}
