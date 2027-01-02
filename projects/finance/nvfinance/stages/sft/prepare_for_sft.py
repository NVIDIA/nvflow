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
"""Prepare data for supervised fine-tuning."""

from typing import Any

from nvflow.execution import CapturedExecutionStage, declare_task_outputs
from nvflow.execution.commands import build_python_cmd


class PrepareForSFTStage(CapturedExecutionStage):
    """Turn transformed SDG rows into OpenAI-format SFT conversations.

    Writes ``final_result.jsonl`` with one conversation per distinct
    (problem, generation) pair: ``prompt_config`` filled with the row's fields
    as the user turn, and the row's reply as the assistant turn.
    ``nemo_rl.render_sft_data`` then renders them with the model's chat
    template.
    """

    capture_strategy = "run_cmd"

    def build_tasks(
        self,
        config: dict[str, Any],
        cluster: str,
        expname: str,
        run_after: list[str] | None = None,
    ) -> None:
        from nvflow.execution.commands import run_cmd, wrap_arguments

        output_dir = config["output_dir"]
        output_file = f"{output_dir}/final_result.jsonl"
        command = build_python_cmd(
            "nvfinance.utils.sft.prepare_messages",
            input_dir=config["input_dir"],
            prompt_config=config["prompt_config"],
            output_file=output_file,
        )
        with declare_task_outputs(output_file=output_file):
            run_cmd(
                ctx=wrap_arguments(command),
                cluster=cluster,
                log_dir=f"{output_dir}/logs",
                expname=expname,
                run_after=run_after,
            )

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate that required configuration fields are present."""
        if "prepare_data_kwargs" in config:
            raise ValueError(
                "prepare_for_sft.prepare_data_kwargs configured NeMo-Skills' prepare_data; "
                "set prompt_config here and the tokenizer on render_sft_data instead"
            )
        for field in ("input_dir", "output_dir", "prompt_config"):
            if field not in config:
                raise ValueError(f"'{field}' is required in config")
