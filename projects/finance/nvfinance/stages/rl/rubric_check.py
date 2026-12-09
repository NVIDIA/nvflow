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

"""The rubric check's CPU steps: the judge's requests, and the keep or drop decision."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from nvfinance.utils.rl.rubric_check import RUBRIC_CHECKS
from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvfinance.utils.rl.rubric_check"


def _plan(
    context: PlanningContext,
    command: str,
    paths: Iterable[str],
    outputs: Mapping[str, str],
    options: Mapping[str, str | int],
) -> StagePlan:
    from nvflow.execution import plan_run_cmd

    config = dict(context.config)
    output_dir = str(config["output_dir"]).rstrip("/")
    flags = {key: str(config[key]) for key in paths}
    with declare_task_outputs(
        *(ArtifactDeclaration(name, f"{output_dir}/{file}") for name, file in outputs.items())
    ):
        return plan_run_cmd(
            context,
            build_python_cmd(WORKER, command, **flags, output_dir=output_dir, **options),
            cluster=context.target.cluster,
            container=str(config.get("container") or "nemo-gym"),
            log_dir=f"{output_dir}/logs",
            output_dir=output_dir,
            expname=context.expname,
            run_after=list(context.run_after) or None,
            sbatch_kwargs=None,
            installation_command=config.get("installation_command"),
        )


def _validate(
    config: dict[str, Any], paths: tuple[str, ...], options: set[str], stage: str
) -> None:
    from nvflow.core.workflow_structure import reject_unknown_options

    reject_unknown_options(config, {*paths, "output_dir", *options}, stage)
    for key in (*paths, "output_dir"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"'{key}' is required in the {stage}")


class RubricCheckRequestsStage(PlannedExecutionStage):
    """Write ``requests.jsonl``, the judge's Gym rows, and a ``report.json``.

    See :mod:`nvfinance.utils.rl.rubric_check`. ``rubrics`` is ``rubric.build``'s
    output; ``build_negatives`` and ``heldout_negatives`` are method-preparation
    outputs, whose records hold the ``rejected_answer``. ``final_answer_prompt``
    and ``rubric_judge_prompt`` are the finance environment's judge prompt files
    for its binary and rubric reward modes, and ``grader_runs`` (3) how many
    times rubric mode judges each check.
    """

    PATHS = (
        "rubrics",
        "build_negatives",
        "heldout_negatives",
        "final_answer_prompt",
        "rubric_judge_prompt",
    )
    OUTPUTS = {"requests": "requests.jsonl", "report": "report.json"}

    def plan(self, context: PlanningContext) -> StagePlan:
        options = {"grader_runs": int(context.config.get("grader_runs", 3))}
        return _plan(context, "requests", self.PATHS, self.OUTPUTS, options)

    def validate_config(self, config: dict[str, Any]) -> None:
        _validate(config, self.PATHS, {"grader_runs"}, "rubric check requests stage")
        runs = config.get("grader_runs", 3)
        if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
            raise ValueError("'grader_runs' must be a positive integer")


class RubricDecisionStage(PlannedExecutionStage):
    """Write ``kept.jsonl``, ``verdicts.jsonl`` and a ``report.json`` from the judge's replies.

    ``rollouts`` is the judge collection's analyzed outputs folder.
    ``rubric_checks`` (``must_pass``) is ``all`` to keep rubrics on the reward
    every criterion gates.
    """

    PATHS = ("rubrics", "rollouts")
    OUTPUTS = {"kept": "kept.jsonl", "verdicts": "verdicts.jsonl", "report": "report.json"}

    def plan(self, context: PlanningContext) -> StagePlan:
        options = {"rubric_checks": str(context.config.get("rubric_checks", "must_pass"))}
        return _plan(context, "decide", self.PATHS, self.OUTPUTS, options)

    def validate_config(self, config: dict[str, Any]) -> None:
        _validate(config, self.PATHS, {"rubric_checks"}, "rubric decision stage")
        if config.get("rubric_checks", "must_pass") not in RUBRIC_CHECKS:
            raise ValueError(f"'rubric_checks' must be one of {sorted(RUBRIC_CHECKS)}")


__all__ = ["RubricCheckRequestsStage", "RubricDecisionStage"]
