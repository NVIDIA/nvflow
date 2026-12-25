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
"""A copied project installs NVFlow with uv and runs it where it is installed."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

PROJECT_ROOT = Path(__file__).parents[1]
STARTER_ROOT = PROJECT_ROOT / "projects" / "starter"
CHECKOUT_SOURCE = 'nvflow = { path = "../..", editable = true }'

pytestmark = pytest.mark.requires_nemo


def _copy_clean_starter(destination: Path) -> None:
    """Copy the starter without ignored artifacts from local project runs."""
    shutil.copytree(
        STARTER_ROOT,
        destination,
        ignore=shutil.ignore_patterns(".venv", ".pytest_cache", "__pycache__", "*.pyc"),
    )


@pytest.fixture(scope="module")
def uv() -> str:
    executable = shutil.which("uv")
    if executable is None:
        pytest.skip("uv is required for downstream resolution")
    assert executable is not None
    return executable


@pytest.fixture(scope="module")
def nvflow_wheel(uv: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("downstream-wheel")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(output)],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return next(output.glob("nvflow-*.whl"))


def test_copied_starter_installs_nvflow_and_plans_its_workflow(
    tmp_path: Path, uv: str, nvflow_wheel: Path
) -> None:
    project_root = tmp_path / "copied-starter"
    _copy_clean_starter(project_root)
    # A copied project points its NVFlow source at a release; here, the wheel just built.
    pyproject = project_root / "pyproject.toml"
    text = pyproject.read_text()
    assert CHECKOUT_SOURCE in text
    pyproject.write_text(
        text.replace(CHECKOUT_SOURCE, f'nvflow = {{ path = "{nvflow_wheel.as_posix()}" }}')
    )
    (tmp_path / "operator-cluster.yaml").write_text(
        f"executor: slurm\njob_dir: {tmp_path / 'jobs'}\n"
        f"mounts:\n  - {tmp_path / 'workspace'}:/workspace\n"
    )

    environment = os.environ.copy()
    for key in tuple(environment):
        if key.startswith("UV_") or key in {
            "NVFLOW_CONFIG_DIR",
            "NVFLOW_PROJECT_PATH",
            "PYTHONPATH",
            "VIRTUAL_ENV",
        }:
            environment.pop(key)
    environment["UV_NO_PROGRESS"] = "1"

    synced = subprocess.run(
        [uv, "sync", "--no-dev"],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert synced.returncode == 0, synced.stderr
    scripts = "Scripts" if os.name == "nt" else "bin"
    python = project_root / ".venv" / scripts / ("python.exe" if os.name == "nt" else "python")
    installed = subprocess.run(
        [
            str(python),
            "-c",
            (
                "import json; from importlib import metadata; "
                "print(json.dumps({d.metadata['Name']: d.version "
                "for d in metadata.distributions()}))"
            ),
        ],
        cwd=project_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    versions = {
        canonicalize_name(name): version for name, version in json.loads(installed.stdout).items()
    }
    # The starter's example stage still generates through NeMo-Skills.
    assert {"nvflow", "nemo-run", "ray", "nemo-skills", "torch"} <= set(versions)
    # The project's copy of NVFlow's overrides and constraints keeps every floor.
    root_uv = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["tool"]["uv"]
    for value in (*root_uv["override-dependencies"], *root_uv["constraint-dependencies"]):
        requirement = Requirement(value)
        version = versions.get(canonicalize_name(requirement.name))
        if version is not None:
            assert requirement.specifier.contains(version, prereleases=True), (value, version)

    version = subprocess.run(
        [uv, "run", "--no-sync", "nvflow", "version"],
        cwd=project_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert version.stdout.startswith("NVFlow version ")

    planned = subprocess.run(
        [
            uv,
            "run",
            "--no-sync",
            "nvflow",
            "plan",
            "--workflow",
            "starter:generate",
            "--cluster",
            "operator-cluster",
        ],
        cwd=project_root,
        env={**environment, "NVFLOW_CONFIG_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert planned.returncode == 0, planned.stderr
    assert "generate_answer" in planned.stdout
