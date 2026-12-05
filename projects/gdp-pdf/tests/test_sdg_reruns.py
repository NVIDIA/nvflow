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
"""What happens when a model call is run a second time, and when a job fails quietly."""

import json

import pytest
from nvgdp_pdf import eval_report
from nvgdp_pdf.sdg import calls as sdg_calls
from nvgdp_pdf.sdg import grading as sdg_grading
from nvgdp_pdf.sdg import pipeline
from nvgdp_pdf.sdg import worker as sdg_worker
from nvgdp_pdf.sdg.client import parse_json
from nvgdp_pdf.sdg.storage import atomic_json, finish, in_shard, write_rows


class FakeClient:
    """A model endpoint that answers from a list: an exception is a refused call, a string is the answer."""

    answers: list = []
    sent = 0

    def __init__(self, runtime, prompts, log, cache):
        pass

    def image_url(self, path):
        return "data:"

    def post(self, payload, key):
        FakeClient.sent += 1
        answer = FakeClient.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        choice = {"finish_reason": "stop", "message": {"content": answer}}
        return {"choices": [choice], "usage": {}}, 1.0

    def close(self):
        pass


def test_a_call_without_an_answer_is_sent_again_and_an_answer_is_never_requested_twice(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sdg_calls, "ModelClient", FakeClient)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "ask.yaml").write_text("system: Answer in JSON.\n")
    config = {
        "prompts": str(prompts),
        "runtime": {"api_base": "http://endpoint", "model": "m"},
        "sampling": {},
        "output_dir": str(tmp_path / "out"),
    }
    FakeClient.sent, FakeClient.answers = 0, [RuntimeError("429"), '{"ok": 1}']

    with pytest.raises(RuntimeError, match="429"):  # refused: no answer was saved
        sdg_calls.call(config, "ask.yaml", {"q": 1})
    assert sdg_calls.call(config, "ask.yaml", {"q": 1}) == {"ok": 1}  # the rerun sends it again
    assert sdg_calls.call(config, "ask.yaml", {"q": 1}) == {
        "ok": 1
    }  # and then reads the saved answer
    assert FakeClient.sent == 2

    FakeClient.answers = ["not JSON at all", '{"ok": 2}']
    with pytest.raises(ValueError):  # an answer came back, unusable
        sdg_calls.call(config, "ask.yaml", {"q": 2})
    with pytest.raises(RuntimeError, match="not requested again"):
        sdg_calls.call(config, "ask.yaml", {"q": 2})
    assert FakeClient.sent == 3

    # Neither the node nor a timeout names the call: its saved answer is read on another node.
    FakeClient.sent, FakeClient.answers = 0, ['{"ok": 3}']
    for node in ("a", "b"):
        runtime = {"api_base": f"http://{node}/v1", "model": "m", "timeout_seconds": ord(node)}
        own = {"prompts": "", "runtimes": {"x": runtime}, "sampling": {"x": {}}}
        assert sdg_calls.rendered_call(own, tmp_path, "w.yaml", "Write.", {}, (), "x") == {"ok": 3}
    assert FakeClient.sent == 1


def test_a_list_of_tasks_with_words_around_it_stays_a_list():
    assert parse_json('Here are the tasks: [{"request": "a"}] Done.') == [{"request": "a"}]
    assert parse_json('Sure. {"tasks": [{"request": "a"}]}') == {"tasks": [{"request": "a"}]}
    # A hosted reasoning model can put its thinking inline before the answer.
    assert parse_json('<think>{"draft": 1}</think>\n{"tasks": []}') == {"tasks": []}
    with pytest.raises(json.JSONDecodeError):
        parse_json("no JSON here")


def test_grade_fails_when_the_judge_failed_for_most_answers(tmp_path, monkeypatch):
    def fake_grading(config):
        statuses = ["grading_incomplete"] * 9 + ["completed"]
        write_rows(tmp_path / "grading/grades.jsonl", [{"status": status} for status in statuses])
        return {"graded": 1}

    monkeypatch.setattr(sdg_grading, "run_grading", fake_grading)
    monkeypatch.setattr(sdg_calls, "api_config", lambda config, output, model: {})
    config = {
        "output_dir": str(tmp_path),
        "judge_prompts": "judge",
        "settings": {"judge": {"protocol": "per-criterion"}},
        "rollouts": "rollouts.jsonl",
    }
    with pytest.raises(RuntimeError, match="Systemic judge errors"):
        sdg_worker.grade(config)
    # A stage that failed leaves no completion file: a later run does it again.
    assert not (tmp_path / "completion.json").exists()
    assert json.loads((tmp_path / "failure.json").read_text())["statuses"] == {
        "grading_incomplete": 9,
        "completed": 1,
    }


def test_report_reads_a_single_answer_run_without_the_average_in_the_key():
    row = {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "response": {"status": "completed"},
        "criterion_evaluations": [],
    }
    metrics = {"agent_metrics": {"pass@1/all_pass": 100.0, "pass@1/mean_criterion_pass": 100.0}}
    summary = eval_report.summarize([row], [row], metrics, expected_repeats=1)
    assert summary["all_criteria_passed"] == 100.0


def test_a_finished_stage_is_not_run_again_and_the_filter_always_is(tmp_path, monkeypatch):
    from nvgdp_pdf.sdg import costs

    ran = []

    def operation(name, summary):
        return lambda config: ran.append(name) or finish(config["output_dir"], summary)

    monkeypatch.setattr(costs, "install", lambda path, name: None)
    monkeypatch.setitem(sdg_worker.OPERATIONS, "verify", operation("verify", {"verified": 3}))
    monkeypatch.setitem(sdg_worker.OPERATIONS, "filter", operation("filter", {"selected": 1}))
    verify = {"operation": "verify", "output_dir": str(tmp_path / "verify")}
    assert sdg_worker.run_stage(verify) == {"verified": 3}
    # Submitted again, the stage returns what it saved: the file the student answered stays as it is.
    assert sdg_worker.run_stage(verify) == {"verified": 3, "reused": True} and ran == ["verify"]
    # Without its completion file the stage is done again.
    (tmp_path / "verify/completion.json").unlink()
    assert sdg_worker.run_stage(verify) == {"verified": 3} and ran == ["verify", "verify"]
    # The filter calls no model and no stage reads it: it is computed every time.
    select = {"operation": "filter", "output_dir": str(tmp_path / "filter")}
    assert [sdg_worker.run_stage(select) for _ in range(2)] == [{"selected": 1}] * 2
    assert ran[2:] == ["filter", "filter"]


def test_a_stage_that_fails_leaves_no_completion_file(tmp_path):
    assert finish(tmp_path, {"tasks": 4}) == {"tasks": 4}
    with pytest.raises(RuntimeError, match="Systemic"):
        finish(tmp_path, {"errors": 9}, "Systemic errors")
    assert not (tmp_path / "completion.json").exists()
    assert json.loads((tmp_path / "failure.json").read_text()) == {"errors": 9}
    finish(tmp_path, {"tasks": 5}, False)
    assert not (tmp_path / "failure.json").exists()
    assert json.loads((tmp_path / "completion.json").read_text()) == {"tasks": 5}


def test_a_row_is_in_one_shard_whatever_else_is_in_the_file():
    keys = [f"pair-{n}" for n in range(200)]
    for count in (1, 3, 8):
        homes = {key: [i for i in range(count) if in_shard(key, [i, count])] for key in keys}
        assert all(len(found) == 1 for found in homes.values())
        assert {found[0] for found in homes.values()} == set(range(count))  # no shard is left empty


def test_a_sharded_stage_folder_keeps_its_number_of_shards(tmp_path, monkeypatch):
    from nvgdp_pdf.sdg import costs

    first = tmp_path / "author/shard-0"
    first.mkdir(parents=True)
    sdg_worker.claim_shard(first, [0, 2])
    sdg_worker.claim_shard(first, [0, 2])  # the same split again: a rerun
    with pytest.raises(ValueError, match="another number of shards"):
        sdg_worker.claim_shard(first, [0, 4])
    # A folder left by a larger split would be read as part of this run.
    (tmp_path / "author/shard-3").mkdir()
    second = tmp_path / "author/shard-1"
    second.mkdir()
    with pytest.raises(ValueError, match="another number of shards"):
        sdg_worker.claim_shard(second, [1, 2])
    # The worker checks this before the stage does anything: a finished shard is not reused under
    # another split, and a new shard beside folders of another split is not started.
    monkeypatch.setattr(costs, "install", lambda path, name: None)
    monkeypatch.setitem(sdg_worker.OPERATIONS, "author", lambda config: pytest.fail("ran"))
    atomic_json(first / "completion.json", {})
    for index in (0, 2):
        folder = tmp_path / f"author/shard-{index}"
        config = {"operation": "author", "output_dir": str(folder), "shard": [index, 4]}
        with pytest.raises(ValueError, match="another number of shards"):
            sdg_worker.run_stage(config)
    assert not folder.exists()


def test_verify_fails_when_the_stage_before_it_wrote_no_file(tmp_path):
    (tmp_path / "pairs.jsonl").write_text("")
    config = {
        "output_dir": str(tmp_path / "verify"),
        "settings": pipeline.settings(),
        "inputs": str(tmp_path / "pairs.jsonl"),
        "drafts": str(tmp_path / "author/shard-*/drafts.jsonl"),
    }
    with pytest.raises(FileNotFoundError, match="No file matches"):
        sdg_worker.verify(config)
    assert not (tmp_path / "verify/completion.json").exists()


def test_a_resumed_stage_reads_its_answers_on_another_node_and_checks_a_rewritten_task_again(
    tmp_path, monkeypatch
):
    from nvgdp_pdf.sdg import layout
    from test_sdg import checked, good_task, plain_pairs

    monkeypatch.setattr(sdg_calls, "ModelClient", FakeClient)
    pair = plain_pairs(tmp_path)[0]
    pair["shape"] = [{"criteria": 4, "implicit": 1, "avoid": 1}] * 3
    write_rows(tmp_path / "run/pairs.jsonl", [pair])
    run = {"run_dir": str(tmp_path / "run")}
    bad = good_task()
    bad["criteria"][0]["criterion"] += "; and the date"

    def stage(name, node, *answers):
        monkeypatch.setenv("SLURM_MASTER_NODE", node)
        FakeClient.sent = 0
        FakeClient.answers = [a if isinstance(a, Exception) else json.dumps(a) for a in answers]
        config = {**layout.stage_config(name, run), "concurrency": 1, "checker_interval_seconds": 0}
        return getattr(sdg_worker, name)(config)

    # The second author pass was dropped. The shard's one document failed, so the stage did.
    with pytest.raises(RuntimeError, match="Systemic author errors"):
        stage("author", "node-a", {"tasks": [bad]}, RuntimeError("dropped"))
    # Resumed on another node, the first pass is read and only the second is sent.
    summary = stage("author", "node-b", {"tasks": [good_task()]})
    assert summary["author_passes"] == {2: 1} and FakeClient.sent == 1
    # A checker that fails for every task fails the stage, which leaves no completion file.
    with pytest.raises(RuntimeError, match="Systemic checker errors"):
        stage("verify", "node-b", RuntimeError("401"))
    assert not (tmp_path / "run/verify/completion.json").exists()
    assert stage("verify", "node-b", checked(4))["verified"] == 1
    # The saved review is read for the text it was made for; a task written again under the same id
    # is checked again.
    assert stage("verify", "node-b")["verified"] == 1
    drafts = tmp_path / "run/author/shard-0/drafts.jsonl"
    drafts.write_text(drafts.read_text().replace("$412", "$413"))
    again = stage("verify", "node-b", checked(4))
    assert again["verified"] == 1 and again["errors"] == [] and FakeClient.sent == 1


def test_sweeps_stop_on_a_document_the_run_cannot_use_before_any_model_call(tmp_path, monkeypatch):
    from nvgdp_pdf.sdg import layout, student_probe

    folder = tmp_path / "doc"
    folder.mkdir()
    manifest = {"pages": [{"page_number": 1, "text": "Text of page 1", "image": "page-0001.png"}]}
    (folder / "manifest.json").write_text(json.dumps(manifest))  # the page image is missing
    document = {
        "sha256": "sha0",
        "domain": "Legal",
        "pages": 1,
        "document_manifest": str(folder / "manifest.json"),
    }
    (tmp_path / "documents.jsonl").write_text(json.dumps(document) + "\n")
    run = {
        "conditioning": {"skills": True, "failures": True},
        "run_dir": str(tmp_path / "run"),
        "documents": str(tmp_path / "documents.jsonl"),
        "student_model": "/checkpoints/student",
    }
    monkeypatch.setattr(
        sdg_calls, "rendered_call", lambda *a, **k: pytest.fail("a model was called")
    )
    with pytest.raises(FileNotFoundError, match="Page images missing"):
        student_probe.sweeps(layout.stage_config("sweeps", run))
    assert not (tmp_path / "run/sweeps/shard-0/completion.json").exists()
