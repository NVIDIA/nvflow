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
import re
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

PROJECT_ROOT = Path(__file__).parents[1]
STARTER_ROOT = PROJECT_ROOT / "projects" / "starter"
CHECKOUT_SOURCE = 'nvflow = { path = "../..", editable = true }'
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
# A target without ssh_tunnel runs Slurm's commands on the launcher. This stands in
# for each of them: sbatch records the script it is given, and every job stays pending.
STAND_IN_SLURM = """\
#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

record = Path(os.environ["NVFLOW_TEST_SLURM_RECORD"])
command, arguments = Path(sys.argv[0]).name, sys.argv[1:]
if command == "sbatch":
    record.mkdir(parents=True, exist_ok=True)
    job = 1000 + len(list(record.glob("*.json")))
    script = Path(arguments[-1]) if arguments else None
    text = script.read_text() if script is not None and script.is_file() else sys.stdin.read()
    (record / f"{job}.json").write_text(json.dumps({"arguments": arguments, "script": text}))
    print(job if "--parsable" in arguments else f"Submitted batch job {job}")
elif command == "sacct":
    jobs = arguments[arguments.index("-j") + 1] if "-j" in arguments else ""
    print("JobID|JobName|Partition|Account|AllocCPUS|State|ExitCode")
    for job in filter(None, jobs.split(",")):
        print(f"{job}|job|batch|acct|1|PENDING|0:0")
"""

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


def test_copied_starter_installs_nvflow_plans_and_runs_its_workflow(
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
    for mount in ("workspace", "hf_models"):
        (tmp_path / mount).mkdir()
    (tmp_path / "operator-cluster.yaml").write_text(
        f"executor: slurm\njob_dir: {tmp_path / 'jobs'}\n"
        "account: acct\npartition: batch\ngpus_per_node: 8\n"
        'timeouts: {batch: "00:30:00"}\n'
        "env_vars: [HF_HOME=/hf_models]\n"
        "containers: {nemo-gym: gym-image, vllm: vllm-image}\n"
        f"mounts:\n  - {tmp_path / 'workspace'}:/workspace\n"
        f"  - {tmp_path / 'hf_models'}:/hf_models\n"
    )

    environment = os.environ.copy()
    for key in tuple(environment):
        if (
            key.startswith("UV_")
            or SECRET_NAME.search(key)
            or key
            in {
                "NEMORUN_HOME",
                "NVFLOW_CACHE_DIR",
                "NVFLOW_CONFIG_DIR",
                "NVFLOW_PROJECT_PATH",
                "PYTHONPATH",
                "VIRTUAL_ENV",
            }
        ):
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
    # The starter generates through NeMo Gym, so it installs neither NeMo-Skills nor Torch.
    assert {"nvflow", "nemo-run", "ray"} <= set(versions)
    assert not {"nemo-skills", "torch"} & set(versions)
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

    launch = {
        **environment,
        "NVFLOW_CONFIG_DIR": str(tmp_path),
        "NVFLOW_CACHE_DIR": str(tmp_path / "cache"),
        "NEMORUN_HOME": str(tmp_path / "nemo_run"),
    }
    workflow = ["--workflow", "starter:generate", "--cluster", "operator-cluster"]
    planned = subprocess.run(
        [uv, "run", "--no-sync", "nvflow", "plan", *workflow],
        cwd=project_root,
        env=launch,
        capture_output=True,
        text=True,
    )
    assert planned.returncode == 0, planned.stderr
    assert "generate_answer" in planned.stdout

    # run packages the committed project, so commit the copy with the lock uv wrote.
    git_environment = {
        key: value for key, value in environment.items() if not key.startswith("GIT_")
    }
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    for command in (
        ["init", "-q"],
        ["add", "-A"],
        ["commit", "-q", "--no-gpg-sign", "--no-verify", "-m", "Copy"],
    ):
        subprocess.run(
            [*git, *command],
            cwd=project_root,
            env=git_environment,
            check=True,
            capture_output=True,
        )
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    (slurm / "sbatch").write_text(STAND_IN_SLURM)
    (slurm / "sbatch").chmod(0o755)
    for name in ("sacct", "squeue", "scontrol", "scancel"):
        (slurm / name).symlink_to("sbatch")
    record = tmp_path / "submitted"
    ran = subprocess.run(
        [uv, "run", "--no-sync", "nvflow", "run", "--all", *workflow],
        cwd=project_root,
        env={
            **launch,
            "PATH": f"{slurm}{os.pathsep}{launch['PATH']}",
            "NVFLOW_TEST_SLURM_RECORD": str(record),
        },
        capture_output=True,
        text=True,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout == ""

    submitted = [json.loads(path.read_text()) for path in sorted(record.glob("*.json"))]
    job_scripts = [job["script"] for job in submitted]
    gpus = [re.findall(r"^#SBATCH --gpus-per-node=(\d+)", text, re.M) for text in job_scripts]
    images = [sorted(set(re.findall(r"--container-image[= ](\S+)", text))) for text in job_scripts]
    # Render the prompt, collect the reply on one GPU, then analyze it, each after the last.
    assert gpus == [["0"], ["1"], ["0"]]
    assert images == [["gym-image"], ["gym-image", "vllm-image"], ["gym-image"]]
    for job, after in ((submitted[1], 1000), (submitted[2], 1001)):
        assert f"--dependency=afterok:{after}" in " ".join(job["arguments"]) + job["script"]
    assert not any("nemo_skills" in script for script in job_scripts)
    # The jobs run the copy's own code, with the NVFlow installed beside it.
    packaged = set()
    for archive in (tmp_path / "jobs").rglob("*.tar.gz"):
        with tarfile.open(archive) as bundle:
            packaged.update(bundle.getnames())
    assert {"nvflow/__init__.py", "projects/starter/my_project/stage.py"} <= packaged
