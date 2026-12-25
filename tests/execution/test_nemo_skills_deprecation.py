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
"""NVFlow's NeMo-Skills generation API is deprecated and needs NeMo-Skills in the project's environment."""

from __future__ import annotations

import importlib.util
import re
import sys
import warnings
from collections.abc import Callable
from typing import Any

import pytest

from nvflow.cli.main import _format_plan_warnings
from nvflow.execution import PlanningContext, StageExecution, TargetBinding
from nvflow.execution.deprecation import check_nemo_skills_use
from nvflow.execution.operations import plan_generate, task_from_invocation

GENERATION = {
    "output_dir": "/outputs",
    "input_file": "/inputs/questions.jsonl",
    "model": "model",
    "server_address": "http://server:5000/v1",
    "num_chunks": 1,
}
GYM = r"generate with NeMo Gym instead \(nvflow\.integrations\.nemo_gym\.generation, as nvflow/stages/rubric_generation/gym_generation\.py does\)"


def _context(stage: str) -> PlanningContext:
    return PlanningContext(
        stage=stage,
        config={},
        launcher_config={},
        target=TargetBinding.resolve("cluster"),
        expname=stage,
        run_after=(),
    )


@pytest.fixture
def nemo_skills_installed(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    find_spec = importlib.util.find_spec

    def install(installed: bool) -> None:
        def found(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "nemo_skills":
                return object() if installed else None
            return find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", found)
        if not installed:
            monkeypatch.setitem(sys.modules, "nemo_skills", None)

    return install


def test_generation_is_deprecated_in_favour_of_gym(
    nemo_skills_installed: Callable[[bool], None],
) -> None:
    nemo_skills_installed(True)

    with pytest.warns(
        FutureWarning,
        match=rf"Stage 'generate' uses NVFlow's NeMo-Skills generation API, which is deprecated and will be removed; {GYM}",
    ):
        plan = plan_generate(_context("generate"), "", **GENERATION)

    assert plan.tasks


INSTALL = re.escape(
    "which needs NeMo-Skills in the project's environment "
    "(from the root of an NVFlow checkout: uv run --project projects/<name> nvflow ...)"
)


def test_generation_without_nemo_skills_fails_at_plan_time_saying_where_to_get_it(
    nemo_skills_installed: Callable[[bool], None],
) -> None:
    nemo_skills_installed(False)

    with pytest.raises(
        ModuleNotFoundError,
        match=rf"Stage 'generate' uses NVFlow's NeMo-Skills generation API, {INSTALL}, or {GYM}",
    ):
        plan_generate(_context("generate"), "", **GENERATION)


SHIPPED = "the nemo_skills package NVFlow ships to its jobs"


@pytest.mark.parametrize(
    ("command", "keyword", "feature"),
    [
        (
            "python prepare.py",
            {"model": "/models/judge", "server_gpus": 8},
            "run_cmd options only NeMo-Skills implements (model, server_gpus)",
        ),
        (
            "python prepare.py",
            {"stage_kwargs": {"with_sandbox": True}},
            "run_cmd options only NeMo-Skills implements (with_sandbox)",
        ),
        ("python prepare.py", {"with_sandbox": False, "server_nodes": 1, "model": None}, None),
        ("python prepare.py", {"num_gpus": 8, "time_min": "00:30:00"}, None),
        ("python -m nemo_skills.training.prepare_data ++input=a.jsonl", {}, SHIPPED),
        ("python -c 'import nemo_skills'", {}, SHIPPED),
        ("python /nemo_run/code/nemo_skills/training/prepare_data.py", {}, SHIPPED),
        ("python {{NVFLOW_CODE_ROOT}}/nemo_skills/training/prepare_data.py", {}, SHIPPED),
        ("python $NVFLOW_CODE_ROOT/nemo_skills/training/prepare_data.py", {}, SHIPPED),
        ('python "${NVFLOW_CODE_ROOT}/nemo_skills/training/prepare_data.py"', {}, SHIPPED),
        ("cp /data/nemo_skills_outputs/a.jsonl /outputs", {}, None),
        ("cp /data/nemo_skills/a.jsonl /outputs", {}, None),
    ],
)
def test_planned_work_needs_nemo_skills_only_where_nemo_skills_alone_runs_it(
    nemo_skills_installed: Callable[[bool], None],
    command: str,
    keyword: dict[str, Any],
    feature: str | None,
) -> None:
    def plan() -> None:
        task = task_from_invocation(
            _context("prepare"),
            index=0,
            operation="command",
            positional=(),
            keyword={"command": command, **keyword},
        )
        check_nemo_skills_use(StageExecution(stage="prepare", tasks=(task,)))

    nemo_skills_installed(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan()
    deprecations = [str(w.message) for w in caught if w.category is FutureWarning]
    nemo_skills_installed(False)

    if feature is None:
        assert deprecations == []
        plan()
    else:
        [message] = deprecations
        assert f"Stage 'prepare' uses {feature}, which is deprecated" in message
        with pytest.raises(ModuleNotFoundError, match=INSTALL):
            plan()


def test_generation_is_checked_once_where_it_is_planned(
    nemo_skills_installed: Callable[[bool], None],
) -> None:
    nemo_skills_installed(True)
    with pytest.warns(FutureWarning):
        plan = plan_generate(_context("generate"), "", **GENERATION)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_nemo_skills_use(StageExecution(stage="generate", tasks=plan.tasks))

    assert [w for w in caught if w.category is FutureWarning] == []


def test_the_nemo_skills_wrappers_say_where_to_get_it_when_it_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvflow.integrations.nemo_skills import commands

    for name in ("nemo_skills", "nemo_skills.pipeline.generate", "nemo_skills.pipeline.run_cmd"):
        monkeypatch.setitem(sys.modules, name, None)

    for wrapper in (commands.generate, commands.run_cmd):
        with pytest.raises(
            ModuleNotFoundError, match=re.escape("uv run --project projects/<name> nvflow")
        ):
            wrapper(expname="answers")


def test_planning_shows_nvflow_deprecations_but_not_other_packages() -> None:
    def caught(category: type[Warning], filename: str) -> warnings.WarningMessage:
        return warnings.WarningMessage("message", category, filename, 1)

    messages = _format_plan_warnings(
        [
            caught(
                FutureWarning, "/env/lib/python3.13/site-packages/nvflow/execution/operations.py"
            ),
            caught(FutureWarning, "/env/lib/python3.13/site-packages/torch/nn/modules/module.py"),
            caught(DeprecationWarning, "/home/me/nvflow/.venv/lib/python3.13/site-packages/six.py"),
        ]
    )

    assert messages == ["operations: FutureWarning: message"]
