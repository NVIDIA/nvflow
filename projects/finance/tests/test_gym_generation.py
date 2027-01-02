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
"""The settings finance's SDG generation steps send to their models on Gym."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from nvfinance.stages.sdg.generate_answers import GenerateAnswersStage
from nvfinance.stages.shared.gym_generation import check_rollout_config, with_nemo_skills_defaults

from nvflow import load_workflow
from nvflow.execution import PlanningContext, TargetBinding

WORKFLOWS = Path(__file__).parents[1] / "workflows" / "sdg"
NEMO_SKILLS_EXTRA_BODY = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}


def _settings(workflow: str, stage: str) -> dict[str, Any]:
    definition = load_workflow(WORKFLOWS / f"{workflow}.yaml")
    return with_nemo_skills_defaults(definition.config["stages"][stage]["rollout"])


@pytest.mark.parametrize(
    ("workflow", "chunks", "repeats"),
    [
        ("template-based-sdg", 5, 5),
        ("template-based-sdg-demo", 6, 3),
        ("template-based-sdg-smoke", 1, 2),
    ],
)
def test_answers_are_sampled_in_parallel_chunk_jobs(
    workflow: str, chunks: int, repeats: int
) -> None:
    block = _settings(workflow, "generate_answers")

    assert block["num_chunks"] == chunks
    assert block["num_repeats"] == repeats
    assert block["num_samples_in_parallel"] == 512
    assert block["responses_create_params"]["temperature"] == 0.7
    assert block["responses_create_params"]["top_p"] == 0.95
    assert block["models"]["policy"]["gym_model"]["extra_body"] == NEMO_SKILLS_EXTRA_BODY


def test_the_answers_step_asks_for_numbered_reply_files() -> None:
    definition = load_workflow(WORKFLOWS / "template-based-sdg-smoke.yaml")
    config = definition.config["stages"]["generate_answers"]
    context = PlanningContext(
        stage="generate_answers",
        config=config,
        launcher_config=config,
        target=TargetBinding.resolve("test"),
        expname="sdg-generate_answers",
        run_after=(),
        project_context=definition.project_context,
    )

    commands = [task.commands[0].command for task in GenerateAnswersStage().plan(context).tasks]

    replies = next(
        command for command in commands if "nvfinance.utils.shared.gym_replies" in command
    )
    assert "--numbered" in replies


def test_the_smoke_drops_settings_its_small_model_does_not_take() -> None:
    questions = _settings("template-based-sdg-smoke", "generate_questions")
    assert questions["responses_create_params"] == {"temperature": 0.0, "top_p": 0.95}
    assert questions["models"]["policy"]["gym_model"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }

    filter_model = _settings("template-based-sdg-smoke", "filter_answers")["models"]["policy"]
    assert filter_model["server_type"] == "sglang"
    assert filter_model["gym_model"]["vllm_serve_kwargs"] == {"context_length": 32768}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({}, r"stages\.step\.rollout is required"),
        ({"rollout": {"models": {}}}, r"stages\.step\.rollout\.models\.policy is required"),
        ({"rollout": {"models": {"policy": {}}}, "stage_kwargs": {}}, "configured NeMo-Skills"),
        (
            {"rollout": {"max_num_samples": 10, "models": {"policy": {}}}},
            "max_num_samples is unsupported: every row needs a reply",
        ),
    ],
)
def test_a_step_without_its_model_says_what_is_missing(config: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_rollout_config(config, "step")
