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
"""Lazy, narrow NeMo-Skills command entrypoints, for recipes that still import them.

NVFlow's own stages plan command jobs through ``nvflow.execution.commands``.
"""

from __future__ import annotations

import importlib
from typing import Any

from nvflow.execution.commands import ArgumentsContext, wrap_arguments
from nvflow.execution.deprecation import NEMO_SKILLS_ENVIRONMENT
from nvflow.execution.receipts import SubmissionCapture, capture_submissions, record_submission


def generate(*args: Any, **kwargs: Any) -> Any:
    """Call only the NeMo-Skills generation leaf module.

    Deprecated with NVFlow's NeMo-Skills generation API; needs NeMo-Skills installed.
    """
    result = _nemo_skills_function("nemo_skills.pipeline.generate", "generate")(*args, **kwargs)
    _record_submission(kwargs, result)
    return result


def run_cmd(*args: Any, **kwargs: Any) -> Any:
    """Call only the NeMo-Skills command leaf module; needs NeMo-Skills installed."""
    result = _nemo_skills_function("nemo_skills.pipeline.run_cmd", "run_cmd")(*args, **kwargs)
    _record_submission(kwargs, result)
    return result


def _nemo_skills_function(module: str, name: str) -> Any:
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0] != "nemo_skills":
            raise
        raise ModuleNotFoundError(
            f"{module} {NEMO_SKILLS_ENVIRONMENT}", name="nemo_skills"
        ) from error


def _record_submission(kwargs: dict[str, Any], result: Any) -> None:
    experiment = kwargs.get("expname")
    if isinstance(experiment, str):
        record_submission(experiment, result)


__all__ = [
    "ArgumentsContext",
    "SubmissionCapture",
    "capture_submissions",
    "generate",
    "record_submission",
    "run_cmd",
    "wrap_arguments",
]
