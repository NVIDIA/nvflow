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
"""The NeMo-Skills script the direct Slurm engine submits planned commands as."""

from dataclasses import dataclass

from nemo_skills.pipeline.utils.scripts import BaseJobScript


@dataclass(kw_only=True)
class BashScript(BaseJobScript):
    """A ``BaseJobScript`` that runs a bash command string."""

    cmd: str = ""

    def __post_init__(self):
        self.set_inline(self.cmd)
        super().__post_init__()


# NeMo-Run saves experiments naming this class by import path, and reads them back for
# dependencies and status; every NVFlow version resolves this path.
BashScript.__module__ = "nvflow.integrations.nemo_gym.job_scripts"

__all__ = ["BashScript"]
