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
"""Every benchmark file a workflow reads from eval/baselines' eval_data stage is one it writes."""

from __future__ import annotations

from pathlib import Path

import pytest

from nvflow import load_workflow

WORKFLOWS = Path(__file__).parents[1] / "workflows"


def _eval_data_files() -> set[str]:
    stage = load_workflow(WORKFLOWS / "eval/baselines.yaml").stage_runtime_config("eval_data")
    return {f"{stage['output_dir']}/{entry['output_file']}" for entry in stage["benchmarks"]}


def test_baselines_read_each_benchmark_from_a_file_eval_data_writes() -> None:
    environments = load_workflow(WORKFLOWS / "eval/baselines.yaml").config["environments"]

    assert {environment["input_data"] for environment in environments.values()} <= (
        _eval_data_files()
    )


@pytest.mark.parametrize("question_set", ["sft", "rl"])
def test_vals11_decontaminates_against_files_eval_data_writes(question_set: str) -> None:
    workflow = load_workflow(WORKFLOWS / f"sdg/vals11-prepare-{question_set}.yaml")
    decontaminate = workflow.stage_runtime_config("merge_questions")["substages"]["decontaminate"]
    # A reference under outputs is a benchmark file another workflow prepares.
    prepared = {
        name: reference["path"]
        for name, reference in decontaminate["references"].items()
        if reference["path"].startswith("/workspace/outputs/")
    }

    assert "fabv2" in prepared
    assert set(prepared.values()) <= _eval_data_files()
