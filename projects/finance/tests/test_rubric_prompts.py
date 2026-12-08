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

from __future__ import annotations

import string
from pathlib import Path

import pytest
import yaml

from nvflow.integrations.nemo_gym.responses import load_prompt_template, render_prompt

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SHARED = Path(__file__).resolve().parents[3] / "nvflow/stages/rubric_generation/prompts"


def _prompt(path: Path) -> dict[str, str]:
    return yaml.safe_load(path.read_text())


def _fields(template: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(template) if field}


@pytest.mark.parametrize(
    ("override", "shared"),
    [
        ("rubric_generation_contrastive.yaml", "openrubric_contrastive.yaml"),
        ("rubric_negative.yaml", "rank_answers.yaml"),
        ("rubric_heldout_negative.yaml", "rank_answers.yaml"),
    ],
)
def test_each_override_takes_its_shared_prompts_fields(override: str, shared: str) -> None:
    ours = _prompt(PROMPTS / override)
    theirs = _prompt(SHARED / shared)

    assert set(ours) == set(theirs) == {"system", "user"}
    for key in ("system", "user"):
        assert _fields(ours[key]) == _fields(theirs[key])
    ours["system"].format()


@pytest.mark.parametrize(
    "path",
    [
        *sorted(SHARED.glob("*.yaml")),
        *(PROMPTS / f"rubric_{name}.yaml" for name in ("generation_contrastive", "negative")),
        PROMPTS / "rubric_heldout_negative.yaml",
    ],
    ids=lambda path: path.name,
)
def test_each_rubric_prompt_renders_on_gym_with_its_json_braces(path: Path) -> None:
    system, user = load_prompt_template(path)
    templates = [template for template in (system, user) if template]
    row = {field: f"<{field}>" for template in templates for field in _fields(template)}

    for template in templates:
        rendered = render_prompt(row, template)
        assert "{{" not in rendered and "}}" not in rendered
        assert ("{{" in template) <= ("{" in rendered)
        assert all(f"<{field}>" in rendered for field in _fields(template))
