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
"""A project's cpu_container picks the role of the commands that name none."""

from __future__ import annotations

from typing import Any

import pytest

from nvflow.execution import PlanningContext, TargetBinding, default_cpu_container, plan_run_cmd
from nvflow.project import ProjectResolver


def _context(project: str | None, config: dict[str, Any] | None = None) -> PlanningContext:
    return PlanningContext(
        stage="step",
        config=config or {},
        launcher_config=config or {},
        target=TargetBinding.resolve("test-cluster"),
        expname="workflow-step",
        run_after=(),
        project_context=ProjectResolver().resolve_reference(project) if project else None,
    )


@pytest.mark.parametrize(
    ("project", "expected"),
    [("finance", "nvflow"), ("hopchain", "nemo-skills"), (None, "nemo-skills")],
)
def test_commands_without_a_container_run_in_the_projects_role(
    project: str | None, expected: str
) -> None:
    context = _context(project)

    task = plan_run_cmd(context, "python -m worker").tasks[0]

    assert default_cpu_container(context) == expected
    assert task.commands[0].container == expected


def test_a_stage_that_names_a_container_keeps_it() -> None:
    context = _context("finance", {"stage_kwargs": {"container": "nemo-gym"}})

    assert plan_run_cmd(context, "python -m worker").tasks[0].commands[0].container == "nemo-gym"
    assert (
        plan_run_cmd(context, "python -m worker", container="vllm").tasks[0].commands[0].container
        == "vllm"
    )
