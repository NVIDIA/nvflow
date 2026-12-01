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
"""Guard the Trivy CI policy and its first-match rule ordering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI_TEXT = (ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
CI: dict[str, Any] = yaml.safe_load(CI_TEXT)


def _rule(job: dict[str, Any], expression_fragment: str) -> dict[str, Any]:
    matches = [rule for rule in job["rules"] if expression_fragment in str(rule.get("if", ""))]
    assert len(matches) == 1
    return matches[0]


def test_merge_requests_use_delta_policy_before_generic_override() -> None:
    job = CI["trivy-repository-scan"]
    rules = job["rules"]
    mr_index = next(
        index
        for index, rule in enumerate(rules)
        if 'CI_PIPELINE_SOURCE == "merge_request_event"' in rule.get("if", "")
    )
    override_indices = [
        index
        for index, rule in enumerate(rules)
        if 'TRIVY_REPOSITORY_SCAN == "true"' in rule.get("if", "")
        and 'CI_PIPELINE_SOURCE == "schedule"' not in rule.get("if", "")
    ]

    assert override_indices
    assert all(mr_index < index for index in override_indices)
    assert "CI_MERGE_REQUEST_TARGET_BRANCH_SHA" in "\n".join(job["script"])
    assert "--skip-db-update" in "\n".join(job["script"])


def test_only_protected_main_schedules_run_the_report_scan() -> None:
    job = CI["trivy-repository-scan"]
    rules = job["rules"]
    assert not any(rule.get("if") == '$CI_COMMIT_BRANCH == "dev"' for rule in rules)

    scheduled = [
        rule
        for rule in rules
        if 'CI_PIPELINE_SOURCE == "schedule"' in rule.get("if", "") and rule.get("when") != "never"
    ]
    assert len(scheduled) == 2
    assert all('$CI_COMMIT_BRANCH == "main"' in rule["if"] for rule in scheduled)
    assert all('$CI_COMMIT_REF_PROTECTED == "true"' in rule["if"] for rule in scheduled)
    assert '[ "$CI_COMMIT_BRANCH" = "main" ]' in "\n".join(job["script"])

    # Rules match first-to-last: the two report schedules match before the catch-all "never".
    never_index = rules.index({"if": '$CI_PIPELINE_SOURCE == "schedule"', "when": "never"})
    assert all(rules.index(rule) < never_index for rule in scheduled)

    on_demand = [rule["if"] for rule in rules if 'TRIVY_REPOSITORY_SCAN == "true"' in rule["if"]]
    assert not any(expression == '$TRIVY_REPOSITORY_SCAN == "true"' for expression in on_demand)
    assert all('CI_PIPELINE_SOURCE == "push"' not in expression for expression in on_demand)


def test_scan_policy_cannot_be_downgraded_by_a_custom_variable() -> None:
    job = CI["trivy-repository-scan"]
    script = "\n".join(job["script"])

    assert "TRIVY_SCAN_MODE" not in CI_TEXT
    assert 'SCAN_POLICY="strict"' in script
    assert 'SCAN_POLICY="delta"' in script
    assert 'SCAN_POLICY="report"' in script
    assert 'case "$SCAN_POLICY"' in script


def test_release_tags_keep_the_strict_gate_and_merges_to_main_run_nothing() -> None:
    assert "CI_COMMIT_TAG" in _rule(CI["trivy-repository-scan"], "CI_COMMIT_TAG")["if"]
    assert any("CI_COMMIT_TAG" in rule.get("if", "") for rule in CI["publish"]["rules"])
    # GitLab mirrors GitHub main, so any job rule that matches a main push would run after
    # every merged PR. Only scheduled pipelines may target main.
    for name, job in CI.items():
        for rule in job.get("rules", []) if isinstance(job, dict) else []:
            expression = rule.get("if", "")
            if '$CI_COMMIT_BRANCH == "main"' in expression:
                assert 'CI_PIPELINE_SOURCE == "schedule"' in expression, name


def test_a_schedule_without_variables_runs_no_job() -> None:
    # A schedule selects its jobs with its own variables. The first rule a schedule could
    # match without them must be "never": otherwise, as with a rule gated only by GitLab's
    # predefined variables or by a negated check such as `!= "true"`, a rule without `if`,
    # or a job without rules, the job runs on every schedule. A job without rules also
    # runs on every mirrored merge. Rules using `||` or `!` are held to "never" outright.
    keywords = {"default", "include", "stages", "variables", "workflow"}
    jobs = {
        name: job
        for name, job in CI.items()
        if isinstance(job, dict) and not name.startswith(".") and name not in keywords
    }
    selector = re.compile(
        r"\$(?!CI_|GITLAB_)[A-Z][A-Z0-9_]*\b"
        r"(?!\s*(?:!=|!~|==\s*(?:null\b|\"\"|'')))"
    )
    assert jobs
    for name, job in jobs.items():
        assert job.get("rules"), name
        for rule in job["rules"]:
            expression = rule.get("if", "")
            if "||" not in expression and not re.search(r"!(?![=~])", expression):
                if selector.search(expression):
                    continue
                source = re.search(r'CI_PIPELINE_SOURCE == "(\w+)"', expression)
                if source and source.group(1) != "schedule":
                    continue
            assert rule.get("when") == "never", name
            break


def test_candidate_cannot_supply_trivy_ignore_policy() -> None:
    script = "\n".join(CI["trivy-repository-scan"]["script"])
    assert script.count("--ignorefile /dev/null") == 2
    assert script.count("--config /dev/null") == 2
    assert "--policy delta" in script
    assert "--policy strict" in script
    assert "--policy report" in script


def test_scheduled_issue_job_is_protected_and_consumes_scan_artifacts() -> None:
    job = CI["trivy-repository-remediation"]
    assert job["needs"] == [{"job": "trivy-repository-scan", "artifacts": True}]
    assert job["before_script"] == []
    assert job["resource_group"] == "trivy-repository-remediation"
    assert "update_trivy_issue.py" in "\n".join(job["script"])
    assert len(job["rules"]) == 2
    assert all('$CI_COMMIT_REF_PROTECTED == "true"' in rule["if"] for rule in job["rules"])
    assert all('$CI_COMMIT_BRANCH == "main"' in rule["if"] for rule in job["rules"])
    assert "TRIVY_ISSUE_TOKEN" not in "\n".join(CI["trivy-repository-scan"]["script"])


def test_promotion_requires_two_immutable_platform_inputs() -> None:
    job = CI["promotion-container-image-scan"]
    matrix = job["parallel"]["matrix"]
    assert {entry["TRIVY_PLATFORM"] for entry in matrix} == {"linux/amd64", "linux/arm64"}
    script = "\n".join(job["script"])
    assert "TRIVY_IMAGE_AMD64" in script
    assert "TRIVY_IMAGE_ARM64" in script
    assert "@sha256:[0-9a-f]{64}$" in script
    assert 'TRIVY_IMAGE_AMD64" != "$TRIVY_IMAGE_ARM64' in script
    assert script.count("--config /dev/null") == 2
    assert script.count("--ignorefile /dev/null") == 2
    assert "validate_trivy_image_report.py" in script
    assert "--ignore-unfixed --exit-code 1" in script
    assert job["rules"] == [{"if": '$TRIVY_IMAGE_PROMOTION == "true"'}]
