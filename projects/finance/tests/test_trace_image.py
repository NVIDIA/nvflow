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
"""Resolve the opt-in Gym worker the way scripts/build_images.sh invokes Bake."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TRACE_REVISION = "9428d9e5e5494bd632866f165e858eb06c01b0e2"


def test_trace_image_keeps_the_standard_workers_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (ROOT / "docker-bake.hcl").is_file():
        pytest.skip("the image build requires the NVFlow checkout")
    if (
        not shutil.which("docker")
        or subprocess.run(["docker", "buildx", "version"], capture_output=True).returncode
    ):
        pytest.skip("Docker Buildx is required to resolve the worker images")

    def plan(*targets: str) -> dict:
        output = subprocess.check_output(
            ["docker", "buildx", "bake", *targets, "--print"], cwd=ROOT
        )
        return json.loads(output)["target"]

    monkeypatch.setenv("REGISTRY", "example.invalid/dev")
    monkeypatch.delenv("FINANCE_TRACE_GYM_COMMIT", raising=False)
    monkeypatch.delenv("BUILDX_BAKE_FILE_SEPARATOR", raising=False)
    monkeypatch.setenv("BUILDX_BAKE_FILE", "docker-bake.hcl")
    standard = plan("nemo-gym", "nemo-rl")
    monkeypatch.setenv(
        "BUILDX_BAKE_FILE",
        os.pathsep.join(["docker-bake.hcl", "projects/finance/configs/docker-bake.trace.hcl"]),
    )
    assert plan("nemo-gym", "nemo-rl") == standard

    trace = plan("finance-trace-gym")
    worker = trace["finance-trace-gym"]
    base = trace["finance-trace-gym-base"]
    assert worker["contexts"]["nemo-gym-base"] == "target:finance-trace-gym-base"
    assert worker["dockerfile"] == "dockerfiles/Dockerfile.nemo-gym"
    assert worker["tags"] == ["example.invalid/dev/nvflow-finance-trace-gym:9428d9e"]
    assert set(worker["platforms"]) == {"linux/amd64", "linux/arm64"}
    assert worker["args"]["NEMO_GYM_COMMIT"] == TRACE_REVISION
    assert base["context"] == f"https://github.com/NVIDIA-NeMo/Gym.git#{TRACE_REVISION}"
    assert base["args"]["GYM_GIT_REF"] == base["args"]["NEMO_GYM_COMMIT"] == TRACE_REVISION

    arena = plan("finance-trace-arena")
    assert arena["finance-trace-arena"]["contexts"]["trace-worker"] == "target:finance-trace-gym"
    assert arena["finance-trace-arena"]["tags"] == [
        "example.invalid/dev/nvflow-finance-trace-arena:9428d9e"
    ]
    assert arena["finance-trace-gym-base"]["context"] == base["context"]
