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
"""Planned work that still needs NeMo-Skills, which NVFlow no longer installs.

Such work keeps running, with a warning, where the project's environment installs
NeMo-Skills; without it, planning fails before anything is submitted.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import warnings
from typing import TYPE_CHECKING, Any

from nvflow.core.code_root import CODE_ROOT_TOKEN

if TYPE_CHECKING:
    from nvflow.execution.contracts import StageExecution

NEMO_SKILLS_COMMAND_DEFAULTS: dict[str, Any] = {
    "dry_run": False,
    "get_random_port": False,
    "keep_mounts_for_sandbox": False,
    "model": None,
    "mount_paths": None,
    "reuse_code_exp": None,
    "sandbox_container": None,
    "sandbox_mounts": None,
    "server_address": None,
    "server_args": "",
    "server_container": None,
    "server_entrypoint": None,
    "server_gpus": None,
    "server_nodes": 1,
    "server_type": None,
    "with_sandbox": False,
}
"""The ``run_cmd`` options only NeMo-Skills implements, at the values that leave them unused."""

NEMO_SKILLS_ENVIRONMENT = (
    "needs NeMo-Skills in the project's environment "
    "(from the root of an NVFlow checkout: uv run --project projects/<name> nvflow ...)"
)

GYM_GENERATION = (
    "generate with NeMo Gym instead (nvflow.integrations.nemo_gym.generation, as "
    "nvflow/stages/rubric_generation/gym_generation.py does)"
)

# Jobs reach the shipped package by module name or under the code root, which a command
# names as the container path, the planning token or the job's variable; a nemo_skills
# folder elsewhere, such as in a data path, is not the package.
_CODE_ROOTS = ("/nemo_run/code", re.escape(CODE_ROOT_TOKEN), r"\$\{?NVFLOW_CODE_ROOT\}?")
_RUNS_NEMO_SKILLS = re.compile(
    rf"(?:-m\s+|\bimport\s+|\bfrom\s+|(?:{'|'.join(_CODE_ROOTS)})/)nemo_skills\b"
)


def nemo_skills_command_options(parameters: dict[str, Any]) -> tuple[str, ...]:
    """Return the options of a ``run_cmd`` task that only NeMo-Skills' ``run_cmd`` implements."""
    return tuple(
        sorted(
            key
            for key, unused in NEMO_SKILLS_COMMAND_DEFAULTS.items()
            if key in parameters and parameters[key] != unused
        )
    )


def deprecated_nemo_skills_use(stage: str, feature: str, remedy: str = GYM_GENERATION) -> None:
    """Warn that *stage* uses *feature*, which needs NeMo-Skills, or fail without it."""
    try:
        installed = (
            sys.modules.get("nemo_skills") is not None
            or importlib.util.find_spec("nemo_skills") is not None
        )
    except ImportError:
        installed = False
    if not installed:
        raise ModuleNotFoundError(
            f"Stage {stage!r} uses {feature}, which {NEMO_SKILLS_ENVIRONMENT}, or {remedy}",
            name="nemo_skills",
        )
    warnings.warn(
        f"Stage {stage!r} uses {feature}, which is deprecated and will be removed; {remedy}",
        FutureWarning,
        stacklevel=2,
    )


def check_nemo_skills_use(execution: StageExecution) -> None:
    """Apply :func:`deprecated_nemo_skills_use` to a stage's tasks, once per stage.

    Generation is checked where it is planned.
    """
    for task in execution.tasks:
        parameters = task.parameters
        if task.operation == "nemo_skills.generate" or "generation_invocation" in parameters:
            continue
        if task.operation == "command":
            stage_kwargs = parameters.get("stage_kwargs")
            options = nemo_skills_command_options(
                {**parameters, **(stage_kwargs if isinstance(stage_kwargs, dict) else {})}
            )
            if options:
                deprecated_nemo_skills_use(
                    execution.stage,
                    f"run_cmd options only NeMo-Skills implements ({', '.join(options)})",
                    "run the command without them, serving any model through NeMo Gym",
                )
                return
        if any(_RUNS_NEMO_SKILLS.search(command.command) for command in task.commands):
            deprecated_nemo_skills_use(
                execution.stage,
                "the nemo_skills package NVFlow ships to its jobs",
                "move these jobs off nemo_skills, or ship it in their image",
            )
            return


__all__ = [
    "GYM_GENERATION",
    "NEMO_SKILLS_COMMAND_DEFAULTS",
    "check_nemo_skills_use",
    "deprecated_nemo_skills_use",
    "nemo_skills_command_options",
]
