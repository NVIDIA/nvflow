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
"""The evaluation report: what it writes, and the runs it refuses to score."""

import pytest
from nvgdp_pdf import eval_report

METRICS = {
    "agent_metrics": {
        "pass@1[avg-of-2]/all_pass": 25.0,
        "pass@1[avg-of-2]/mean_criterion_pass": 62.5,
    }
}


def row(task, answer, status="completed", judge="judge-a"):
    evaluation = {
        "response": {"model": judge},
        "chat_create_params": {"reasoning_effort": "medium"},
    }
    return {
        "_ng_task_index": task,
        "_ng_rollout_index": answer,
        "response": {"status": status},
        "criterion_evaluations": [evaluation],
    }


def test_report_counts_every_answer_and_names_the_judge():
    rows = [row(0, 0), row(0, 1, status="failed"), row(1, 0), row(1, 1, status="incomplete")]
    summary = eval_report.summarize(rows, rows, METRICS, expected_repeats=2)
    assert summary == {
        "tasks": 2,
        "answers_per_task": 2,
        "answers": 4,
        "judge": ["judge-a", "medium"],
        "all_criteria_passed": 25.0,
        "mean_criterion_pass": 62.5,
        "failed_answers": 1,
        "cut_off_answers": 1,
    }
    text = eval_report.markdown(summary)
    assert "2 tasks, 2 answers each; 4 answers graded. Judge: judge-a, medium." in text
    assert "| Answers that pass every criterion | 25.00% |" in text


def test_report_refuses_incomplete_or_mixed_runs():
    rows = [row(0, 0), row(0, 1), row(1, 0), row(1, 1)]
    with pytest.raises(SystemExit, match="Incomplete or duplicate"):
        eval_report.summarize(rows, rows[:3], METRICS)
    with pytest.raises(SystemExit, match="Incomplete or duplicate"):
        eval_report.summarize(rows, [*rows[:3], rows[0]], METRICS)
    with pytest.raises(SystemExit, match="different numbers"):
        eval_report.summarize(rows[:3], rows[:3], METRICS)
    with pytest.raises(SystemExit, match="Expected 6 answers"):
        eval_report.summarize(rows, rows, METRICS, expected_repeats=6)
    mixed = [*rows[:3], row(1, 1, judge="judge-b")]
    with pytest.raises(SystemExit, match="More than one judge"):
        eval_report.summarize(rows, mixed, METRICS)
