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
# Adapted from NeMo-Skills (https://github.com/NVIDIA/NeMo-Skills) at commit
# bcf059af55c20a89f797724598f9908d126153e6, nemo_skills/pipeline/utils/exp.py:
# Copyright (c) 2024, NVIDIA CORPORATION. Licensed under the Apache License, Version 2.0.
"""Install a job's extra packages once, however many processes run its command."""

from __future__ import annotations

import shlex
import uuid


def install_once_per_job(command: str, installation_command: str | None) -> str:
    """Return *command* after *installation_command*, which the job's first process runs.

    The other processes wait for it; any of them fails when the installation does.
    """
    if not installation_command:
        return command
    job_uuid = str(uuid.uuid4())
    lock_file = f"/tmp/pip_install_{job_uuid}_lock"
    install_guard = (
        f"export NEMO_SKILLS_JOB_UUID={job_uuid} && "
        f"if ! [ -f {lock_file} ]; then "
        f"echo 'Starting package installation with UUID: {job_uuid}'; "
        f"touch {lock_file}; "
        f"echo {shlex.quote('Installing packages: ' + installation_command)}; "
        f"if {installation_command}; then "
        f"echo 'Package installation completed successfully'; "
        f"echo 'done' > {lock_file}; "
        f"else "
        f"echo 'Package installation failed'; "
        f"echo 'failed' > {lock_file}; "
        f"exit 1; "
        f"fi; "
        f"else "
        f"echo 'Waiting for package installation to complete (UUID: {job_uuid})'; "
        f'while [ ! -f {lock_file} ] || [ "$(cat {lock_file} 2>/dev/null)" != "done" ]; do '
        f'if [ -f {lock_file} ] && [ "$(cat {lock_file} 2>/dev/null)" = "failed" ]; then '
        f"echo 'Package installation failed in another process'; "
        f"exit 1; "
        f"fi; "
        f"sleep 1; "
        f"done; "
        f"echo 'Package installation completed by another process'; "
        f"fi"
    )
    return f"{install_guard} && {command}"


__all__ = ["install_once_per_job"]
