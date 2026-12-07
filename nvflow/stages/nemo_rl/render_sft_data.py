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
"""Render OpenAI-format SFT records once with the model's chat template, for NeMo-RL."""

from __future__ import annotations

import json
import posixpath
import shlex
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from nvflow.execution import ArtifactDeclaration, PlannedExecutionStage, declare_task_outputs

if TYPE_CHECKING:
    from nvflow.execution import PlanningContext, StagePlan

WORKER = "nvflow.stages.nemo_rl.render_sft_data_worker"
OUTPUTS = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "dropped": "dropped.jsonl",
    "report": "report.json",
}
_PATHS = ("train", "validation", "output_dir", "tokenizer")
_OPTIONS = {
    *_PATHS,
    "chat_template",
    "chat_template_kwargs",
    "max_tokens",
    "max_records",
    "max_dropped_share",
}


class RenderSFTDataStage(PlannedExecutionStage):
    """Write the rendered splits, ``dropped.jsonl`` and ``report.json`` in one CPU job.

    See :mod:`nvflow.stages.nemo_rl.render_sft_data_worker`. ``train`` and
    ``validation`` are OpenAI-format SFT files; ``tokenizer``, ``chat_template``
    and ``chat_template_kwargs`` are the model's. ``max_tokens`` should be the
    training's ``data.max_input_seq_length``, ``max_records``, when set, keeps
    each split's first records only, and ``max_dropped_share`` (0.05 by default)
    bounds the dropped records and untrained assistant turns.

    ``nemo_rl.sft`` trains on the output with NeMo-RL's ``openai_format``
    dataset, ``use_preserving_dataset: true``, the passthrough template and
    ``data.add_bos`` and ``data.add_eos`` set to false, since the turns already
    hold every special token. The worker needs ``transformers``, so the job runs
    with the ``nemo-rl`` image's Python.
    """

    def plan(self, context: PlanningContext) -> StagePlan:
        from nvflow.execution import plan_run_cmd
        from nvflow.execution.runtime import NRL_PYTHON_PREAMBLE
        from nvflow.stages.data.step_plan import require_live_inputs

        config = dict(context.config)
        require_live_inputs(context, [config["train"], config["validation"]])
        output_dir = str(config["output_dir"]).rstrip("/")
        flags: dict[str, Any] = {
            "train": config["train"],
            "validation": config["validation"],
            "output_dir": output_dir,
            "tokenizer": config["tokenizer"],
            "max_tokens": int(config["max_tokens"]),
        }
        if config.get("chat_template"):
            flags["chat_template"] = config["chat_template"]
        if config.get("chat_template_kwargs"):
            flags["chat_template_kwargs"] = json.dumps(dict(config["chat_template_kwargs"]))
        if config.get("max_records") is not None:
            flags["max_records"] = int(config["max_records"])
        if config.get("max_dropped_share") is not None:
            flags["max_dropped_share"] = float(config["max_dropped_share"])
        arguments = " ".join(f"--{name} {shlex.quote(str(value))}" for name, value in flags.items())
        with declare_task_outputs(
            *(ArtifactDeclaration(name, f"{output_dir}/{file}") for name, file in OUTPUTS.items())
        ):
            return plan_run_cmd(
                context,
                f"{NRL_PYTHON_PREAMBLE} && $NRL_PYTHON -m {WORKER} {arguments}",
                cluster=context.target.cluster,
                container="nemo-rl",
                log_dir=f"{output_dir}/logs",
                output_dir=output_dir,
                expname=context.expname,
                run_after=list(context.run_after) or None,
                sbatch_kwargs=None,
                installation_command=config.get("installation_command"),
            )

    def validate_config(self, config: dict[str, Any]) -> None:
        from nvflow.core.workflow_structure import reject_unknown_options

        reject_unknown_options(config, _OPTIONS, "nemo_rl.render_sft_data")
        for key in _PATHS:
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError(f"'{key}' is required in nemo_rl.render_sft_data config")
        outputs = {
            posixpath.normpath(f"{config['output_dir']}/{file}") for file in OUTPUTS.values()
        }
        if {posixpath.normpath(config[key]) for key in ("train", "validation")} & outputs:
            raise ValueError("'output_dir' would overwrite the train or validation input")
        if config.get("chat_template") is not None and (
            not isinstance(config["chat_template"], str) or not config["chat_template"]
        ):
            raise ValueError("'chat_template' must be a path")
        if not isinstance(config.get("chat_template_kwargs") or {}, Mapping):
            raise ValueError("'chat_template_kwargs' must be a mapping")
        if not _positive_int(config.get("max_tokens")):
            raise ValueError("'max_tokens' must be a positive integer")
        if config.get("max_records") is not None and not _positive_int(config["max_records"]):
            raise ValueError("'max_records' must be a positive integer")
        share = config.get("max_dropped_share")
        if share is not None and (
            not isinstance(share, int | float) or isinstance(share, bool) or not 0 <= share <= 1
        ):
            raise ValueError("'max_dropped_share' must be between 0 and 1")


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


__all__ = ["RenderSFTDataStage"]
