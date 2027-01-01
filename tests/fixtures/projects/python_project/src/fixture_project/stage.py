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
"""Minimal project-owned stage fixture."""

from nvflow.core import BaseStage
from nvflow.execution import PlanningContext, StageExecution


class NoopStage(BaseStage):
    def execution(self, context: PlanningContext) -> StageExecution:
        return StageExecution.noop(context.stage, "fixture intentionally has no work")


class GenerateStage(BaseStage):
    """The starter's stage before it moved to NeMo Gym: NVFlow's deprecated generation API."""

    def execution(self, context: PlanningContext) -> StageExecution:
        from nvflow.execution import plan_generate

        config = dict(context.config)
        arguments = f"++prompt_config={config['prompt_config']} {config.get('inline_args', '')}"
        return StageExecution.from_plan(
            plan_generate(
                context,
                arguments,
                cluster=context.target.cluster,
                input_file=config["input_file"],
                output_dir=config["output_dir"],
                expname=context.expname,
                run_after=list(context.run_after) or None,
                **config.get("stage_kwargs", {}),
            )
        )
