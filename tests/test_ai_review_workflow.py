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
"""Run the AI review workflow's step scripts against a fake `gh`."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ai-review.yml"
OLD = "1" * 40
NEW = "2" * 40

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("jq") is None,
    reason="the workflow scripts need bash and jq",
)

# Answers the gh calls the scripts make from FAKE_* variables, applying their --jq filters.
FAKE_GH = r"""#!/usr/bin/env bash
args="$*"; jqf=""
while [ $# -gt 0 ]; do [ "$1" = "--jq" ] && { jqf="$2"; shift; }; shift; done
case "$args" in
  *"-X POST"*) echo "$args" >> "${FAKE_CALLS:-/dev/null}" ;;
  *collaborators*permission*) echo "${FAKE_PERMISSION:-write}" ;;
  *"pr view"*isCrossRepository*)
    echo "{\"isCrossRepository\":${FAKE_FORK:-false},\"isDraft\":${FAKE_DRAFT:-false},\"baseRefName\":\"${FAKE_BASE:-main}\",\"headRefOid\":\"$FAKE_HEAD\"}" ;;
  *"pr view"*) echo "{\"number\":7,\"headRefOid\":\"$FAKE_HEAD\"}" ;;
  *"pr diff"*)
    case "${FAKE_DIFF:-ok}" in
      ok) printf 'diff --git a/x b/x\n+%s\n' "$(printf '%0200d' 0)" ;;
      406) echo "HTTP 406: diff too large" >&2; exit 1 ;;
      *) echo "HTTP 502" >&2; exit 1 ;;
    esac ;;
  *"issues/comments/"*)
    id=$(sed -E 's#.*issues/comments/([0-9]+).*#\1#' <<< "$args")
    jq -r --argjson id "$id" '.[] | select(.id == $id) | .body' "$FAKE_COMMENTS" ;;
  *"/comments"*) jq -r "$jqf" "$FAKE_COMMENTS" ;;
  *compare*)
    [ "${FAKE_COMPARE:-ok}" = fail ] && exit 1
    [ "${FAKE_COMPARE:-ok}" = big ] && { printf '%05000d\n' 0; exit 0; }
    echo "diff --git a/y b/y" ;;
  *) echo "unexpected gh call: $args" >&2; exit 9 ;;
esac
"""


def _bot_review(comment_id: int, sha: str) -> dict:
    body = f"<!-- nvflow-ai-review sha={sha} -->\n**AI review** earlier"
    return {"id": comment_id, "user": {"login": "github-actions[bot]"}, "body": body}


@pytest.fixture
def harness(tmp_path: Path):
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    scripts = {
        "authorize": workflow["jobs"]["authorize"]["steps"][0]["run"],
        "acknowledge": workflow["jobs"]["acknowledge"]["steps"][0]["run"],
    }
    for step in workflow["jobs"]["review"]["steps"]:
        if step.get("id") in {"context", "result"}:
            scripts[step["id"]] = step["run"]

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    # macOS base64 has no -w0; encode with the interpreter running the tests.
    encode = "import base64, sys; print(base64.b64encode(open(sys.argv[-1], 'rb').read()).decode())"
    (bin_dir / "base64").write_text(
        f'#!/usr/bin/env bash\nexec "{sys.executable}" -c "{encode}" "$@"\n', encoding="utf-8"
    )
    for path in bin_dir.iterdir():
        path.chmod(0o755)

    comments = tmp_path / "comments.json"
    # A non-bot comment carrying a marker must be ignored.
    spoof = {"id": 6, "user": {"login": "someone"}, "body": f"<!-- nvflow-ai-review sha={NEW} -->"}
    comments.write_text(json.dumps([_bot_review(5, OLD), spoof]), encoding="utf-8")

    def run(script: str, **env: str) -> tuple[int, dict[str, str]]:
        output = tmp_path / "github_output"
        output.write_text("", encoding="utf-8")
        environment = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "NVIDIA/nvflow",
            "RUNNER_TEMP": str(tmp_path),
            "GH_TOKEN": "gh-token",
            "PR_NUMBER": "7",
            "REQUESTER": "someone",
            "DEFAULT_BRANCH": "main",
            "EVENT_NAME": "issue_comment",
            "COMMENT_BODY": "/review",
            "FAKE_HEAD": NEW,
            "FAKE_COMMENTS": str(comments),
            **env,
        }
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", scripts[script]],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
        )
        lines = output.read_text(encoding="utf-8").splitlines()
        return result.returncode, dict(line.split("=", 1) for line in lines if "=" in line)

    return tmp_path, comments, run


def test_first_review_is_full(harness) -> None:
    tmp_path, comments, run = harness
    comments.write_text("[]", encoding="utf-8")
    code, outputs = run("authorize")
    assert code == 0
    assert (outputs["run"], outputs["mode"]) == ("true", "full")


def test_follow_up_starts_from_the_bots_last_review_only(harness) -> None:
    _, _, run = harness
    code, outputs = run("authorize")
    assert code == 0
    assert (outputs["run"], outputs["mode"], outputs["reviewed_sha"]) == ("true", "followup", OLD)


def test_full_command_and_unchanged_head(harness) -> None:
    _, _, run = harness
    assert run("authorize", COMMENT_BODY="/review full")[1]["mode"] == "full"
    outputs = run("authorize", FAKE_HEAD=OLD)[1]
    assert outputs["run"] == "false"
    assert "`/review full`" in outputs["skip_reason"]


@pytest.mark.parametrize(
    ("env", "told_why"),
    [
        ({"COMMENT_BODY": "/reviewer-notes"}, False),
        ({"FAKE_PERMISSION": "read"}, False),
        ({"FAKE_FORK": "true"}, True),
        ({"FAKE_DRAFT": "true"}, True),
        ({"FAKE_BASE": "release"}, True),
    ],
    ids=["not-the-command", "no-write-access", "fork", "draft", "other-base"],
)
def test_skips_without_starting_a_review(harness, env: dict[str, str], told_why: bool) -> None:
    _, _, run = harness
    code, outputs = run("authorize", **env)
    assert code == 0
    assert outputs["run"] == "false"
    # Only a requester with write access gets a reason, which the acknowledge job posts.
    assert bool(outputs.get("skip_reason")) is told_why


def test_acknowledges_an_accepted_command_and_explains_a_skip(harness) -> None:
    tmp_path, _, run = harness
    calls = tmp_path / "calls.txt"
    acknowledge = {"COMMENT_ID": "123", "FAKE_CALLS": str(calls)}

    assert run("acknowledge", RUN="true", SKIP_REASON="", **acknowledge)[0] == 0
    assert calls.read_text().strip() == (
        "api -X POST repos/NVIDIA/nvflow/issues/comments/123/reactions -f content=eyes --silent"
    )

    calls.write_text("")
    reason = "The AI review does not run on drafts. Marking the PR ready for review starts it."
    assert run("acknowledge", RUN="false", SKIP_REASON=reason, **acknowledge)[0] == 0
    assert calls.read_text().strip() == (
        f"api -X POST repos/NVIDIA/nvflow/issues/7/comments -f body={reason} --silent"
    )


def test_follow_up_context_and_its_fallbacks(harness) -> None:
    tmp_path, _, run = harness
    context = {"MODE": "followup", "REVIEWED_SHA": OLD, "MAX_DIFF_BYTES": "600000"}

    code, outputs = run("context", **context)
    assert (code, outputs["mode"], outputs["too_large"]) == (0, "followup", "false")
    assert (
        (tmp_path / ".ai-review" / "previous-review.md")
        .read_text()
        .startswith(f"<!-- nvflow-ai-review sha={OLD} -->")
    )
    assert OLD in (tmp_path / ".ai-review" / "instructions.md").read_text()

    for compare in ("fail", "big"):
        shutil.rmtree(tmp_path / ".ai-review")
        code, outputs = run("context", FAKE_COMPARE=compare, **context)
        assert (code, outputs["mode"]) == (0, "full"), compare
        assert not (tmp_path / ".ai-review" / "changes.diff").exists()


def test_too_large_diffs_and_diff_errors(harness) -> None:
    tmp_path, _, run = harness
    context = {"MODE": "full", "REVIEWED_SHA": "", "MAX_DIFF_BYTES": "600000"}
    code, outputs = run("context", FAKE_DIFF="406", **context)
    assert (code, outputs["too_large"]) == (0, "true")
    shutil.rmtree(tmp_path / ".ai-review")
    assert run("context", FAKE_DIFF="502", **context)[0] != 0


def _execution_file(tmp_path: Path, result: str, *, is_error: bool = False) -> str:
    path = tmp_path / "execution.json"
    message = {"type": "result", "subtype": "success", "is_error": is_error, "result": result}
    path.write_text(json.dumps([{"type": "system"}, message]), encoding="utf-8")
    return str(path)


def _comment(outputs: dict[str, str]) -> str:
    return base64.b64decode(outputs["review"]).decode()


def test_comment_records_the_reviewed_commit_only_for_real_reviews(harness) -> None:
    tmp_path, _, run = harness
    common = {"HEAD_SHA": NEW, "MODEL": "model-id", "INFERENCE_KEY": "inference-key"}

    code, outputs = run(
        "result",
        EXECUTION_FILE=_execution_file(tmp_path, "SHIP\n\nLGTM"),
        TOO_LARGE="false",
        MODE="followup",
        **common,
    )
    assert code == 0
    assert _comment(outputs).startswith(
        f"<!-- nvflow-ai-review sha={NEW} -->\n**Follow-up AI review**"
    )

    code, outputs = run("result", EXECUTION_FILE="", TOO_LARGE="true", MODE="full", **common)
    assert code == 0
    assert _comment(outputs).startswith("<!-- nvflow-ai-review-notice -->")


def test_errors_and_leaked_secrets_are_not_posted(harness) -> None:
    tmp_path, _, run = harness
    common = {
        "HEAD_SHA": NEW,
        "MODEL": "model-id",
        "INFERENCE_KEY": "inference-key",
        "TOO_LARGE": "false",
    }
    failed = _execution_file(tmp_path, "API Error: 400", is_error=True)
    assert run("result", EXECUTION_FILE=failed, MODE="full", **common)[0] != 0
    leaked = _execution_file(tmp_path, "the key is inference-key")
    assert run("result", EXECUTION_FILE=leaked, MODE="full", **common)[0] != 0
