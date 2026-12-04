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
"""Guard the GitHub workflows that the branch rules and the AI review depend on."""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
# Check names the main branch ruleset requires. The DCO app reports "DCO" itself.
REQUIRED_CHECKS = {"Lint check", "Secrets detector", "Test"}


def _workflows() -> dict[str, dict[str, Any]]:
    return {
        path.name: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted(WORKFLOWS.glob("*.yml"))
    }


def test_scripts_that_ci_runs_have_the_same_owners_as_ci() -> None:
    # A script CI runs is part of CI: without its own rule, a change to it would skip the
    # admin approval that .github/ needs. The lookbehind skips upstream installer URLs.
    ci_files = [*WORKFLOWS.glob("*.yml"), ROOT / ".gitlab-ci.yml", ROOT / ".pre-commit-config.yaml"]
    pattern = r"(?<![\w/.-])scripts/[\w./-]+\.(?:py|sh)"
    scripts = {
        match
        for path in ci_files
        for match in re.findall(pattern, path.read_text(encoding="utf-8"))
    }
    rules = [
        line.split()
        for line in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    [ci_owners] = [set(rule[1:]) for rule in rules if rule[0] == "/.github/"]
    assert scripts
    for script in sorted(scripts):
        # As in GitHub, the last matching rule decides the owners.
        owners = [set(rule[1:]) for rule in rules if fnmatchcase(f"/{script}", rule[0])][-1]
        assert owners == ci_owners, script


def test_required_check_names_exist_as_jobs() -> None:
    names = {
        job.get("name") for workflow in _workflows().values() for job in workflow["jobs"].values()
    }
    assert REQUIRED_CHECKS <= names


def test_required_test_check_fails_unless_both_lanes_and_the_build_pass() -> None:
    jobs = _workflows()["unit-tests.yml"]["jobs"]
    [result] = [job for job in jobs.values() if job.get("name") == "Test"]
    assert set(result["needs"]) == {"test", "test-full-deps", "build-wheel"}
    # A skipped required check counts as passing, so the job runs even after a cancel.
    assert result["if"] == "always()"
    script = "\n".join(step["run"] for step in result["steps"])
    assert (
        'test "$MINIMAL_LANE" = success && test "$FULL_DEPS_LANE" = success'
        ' && test "$BUILD" = success'
    ) in script
    assert "uv build" in "\n".join(step.get("run", "") for step in jobs["build-wheel"]["steps"])


def test_workflows_declare_permissions_and_pin_actions_by_sha() -> None:
    for name, workflow in _workflows().items():
        jobs = workflow["jobs"].values()
        assert "permissions" in workflow or all("permissions" in job for job in jobs), name
        for job in jobs:
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                if uses and not uses.startswith("./"):
                    assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", uses), f"{name}: {uses}"


def test_ai_review_model_only_reads_and_a_separate_job_posts() -> None:
    jobs = _workflows()["ai-review.yml"]["jobs"]
    authorize, review, post = jobs["authorize"], jobs["review"], jobs["post"]
    for job in (authorize, review):
        assert job["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert post["permissions"] == {"pull-requests": "write"}

    # Authorization runs outside the review's cancel-in-progress group.
    assert "concurrency" not in authorize
    assert review["needs"] == "authorize"
    assert review["if"] == "needs.authorize.outputs.run == 'true'"
    # tests/test_ai_review_workflow.py runs the authorize and review scripts themselves.

    # The job that reacts to "/review" can write comments, so it runs no code from the
    # repository, and it answers only accepted commands and requesters told why they can't run.
    acknowledge = jobs["acknowledge"]
    assert acknowledge["needs"] == "authorize"
    assert " ".join(acknowledge["if"].split()) == (
        "github.event_name == 'issue_comment' && (needs.authorize.outputs.run == 'true' || "
        "needs.authorize.outputs.skip_reason != '')"
    )
    assert acknowledge["permissions"] == {"issues": "write"}
    assert all("uses" not in step for step in acknowledge["steps"])

    [checkout] = [step for step in review["steps"] if "actions/checkout@" in step.get("uses", "")]
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"

    # With no allow list, reads outside the checkout need an approval a headless run can't give.
    [claude] = [step for step in review["steps"] if "claude-code-action@" in step.get("uses", "")]
    args = claude["with"]["claude_args"]
    assert "--allowedTools" not in args
    disallowed = args.split("--disallowedTools", 1)[1]
    for rule in (
        "Bash",
        "Edit",
        "Write",
        "WebFetch",
        "WebSearch",
        "Read(//proc/**)",
        "Read(./.git/**)",
    ):
        assert rule in disallowed
