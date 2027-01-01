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
"""Regression checks for platform-specific dependency routing."""

from __future__ import annotations

import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from packaging.requirements import Requirement


def test_nvflow_installs_its_launcher_stack_without_nemo_skills_or_torch() -> None:
    repo_root = Path(__file__).parents[1]
    config = tomllib.loads((repo_root / "pyproject.toml").read_text())

    assert config["project"]["requires-python"] == ">=3.13.14,<3.14"
    dependencies = {
        Requirement(value).name.lower(): Requirement(value)
        for value in config["project"]["dependencies"]
    }
    assert {"nemo-run", "ray", "orjson", "huggingface-hub", "pyyaml"} <= set(dependencies)
    assert str(dependencies["ray"].specifier) == "==2.58.0"
    assert dependencies["ray"].extras == {"default"}
    assert dependencies["nemo-run"].url is None
    assert str(dependencies["nemo-run"].specifier) == "==0.13.0"
    assert {"nemo-skills", "torch", "filelock"}.isdisjoint(dependencies)
    # Kept empty for one release so installs that still name them keep working.
    extras = config["project"]["optional-dependencies"]
    assert extras["ray"] == extras["execution"] == []
    assert set(extras) == {"ray", "execution", "dev"}
    assert "index" not in config["tool"]["uv"]
    assert "sources" not in config["tool"]["uv"]
    assert {"httpx", "ray", "urllib3"} <= {
        Requirement(value).name for value in config["tool"]["uv"]["override-dependencies"]
    }
    lock = tomllib.loads((repo_root / "uv.lock").read_text())
    locked = {package["name"] for package in lock["package"]}
    assert {"nemo-run", "ray"} <= locked
    assert {"nemo-skills", "torch", "transformers"}.isdisjoint(locked)
    readme = (repo_root / "README.md").read_text()
    assert "Python 3.13.14" in readme
    assert "Intel macOS is not supported" in readme


def test_projects_are_not_root_workspace_members() -> None:
    repo_root = Path(__file__).parents[1]
    root = tomllib.loads((repo_root / "pyproject.toml").read_text())
    project_files = sorted((repo_root / "projects").glob("*/pyproject.toml"))

    assert "workspace" not in root["tool"]["uv"]
    assert "nvflow" not in root["tool"]["uv"].get("sources", {})
    assert {path.parent.name for path in project_files} == {"finance", "hopchain", "starter"}
    # HopChain still uses NeMo-Skills, so it installs it and takes Torch from the CPU
    # index, as finance's worker packages do; the starter generates through NeMo Gym.
    launcher_dependencies = {
        "finance": {"nvflow"},
        "hopchain": {"nvflow", "pydantic", "nemo-skills", "torch"},
        "starter": {"nvflow"},
    }
    cpu_torch = {"finance", "hopchain"}
    for path in project_files:
        project = tomllib.loads(path.read_text())
        assert project["project"]["requires-python"] == ">=3.13.14,<3.14"
        uv_settings = {"override-dependencies", "constraint-dependencies", "sources"}
        if path.parent.name in cpu_torch:
            uv_settings.add("index")
        assert set(project["tool"]["uv"]) == uv_settings
        # This checkout's NVFlow, from the project's own committed lock.
        assert project["tool"]["uv"]["sources"]["nvflow"] == {"path": "../..", "editable": True}
        assert (path.parent / "uv.lock").is_file()
        assert {
            Requirement(value).name for value in project["project"]["dependencies"]
        } == launcher_dependencies[path.parent.name]
        nvflow = next(
            Requirement(value)
            for value in project["project"]["dependencies"]
            if Requirement(value).name == "nvflow"
        )
        if path.parent.name in {"finance", "starter"}:
            assert not nvflow.specifier.contains("1.2.0")
            assert nvflow.specifier.contains("1.2.1.dev17", prereleases=True)
        else:
            assert nvflow.specifier.contains("1.1")
    assert tomllib.loads((repo_root / "projects/finance/pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]["worker"]
    assert tomllib.loads((repo_root / "projects/hopchain/pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]["worker"]

    dockerfile = (repo_root / "dockerfiles" / "Dockerfile.nvflow").read_text()
    worker_start = dockerfile.index("FROM ${UBUNTU_IMAGE} AS worker-builder")
    client_final = dockerfile.index("FROM ${UBUNTU_IMAGE}\n")
    assert worker_start < client_final, "the client must stay the default (last) target"
    worker_dockerfile = dockerfile[worker_start:client_final]
    client_dockerfile = dockerfile[:worker_start] + dockerfile[client_final:]
    assert (
        "uv sync --project projects/finance --locked --no-dev --extra worker --no-editable \\\n"
        "        --no-install-project"
    ) in worker_dockerfile
    assert "FROM ${UBUNTU_IMAGE} AS nvflow-worker" in worker_dockerfile
    assert "for tool in python python3 ray; do" in worker_dockerfile
    assert "ray.__version__ == '2.58.0'" in worker_dockerfile
    assert "RAY_USAGE_STATS_ENABLED=0" in worker_dockerfile
    assert "DEBIAN_FRONTEND=noninteractive apt-get install" in worker_dockerfile
    # enroot ignores ENV PATH, so the build checks the wrappers jobs run.
    assert (
        "env PATH=/usr/local/bin:/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 python3"
        in worker_dockerfile
    )
    # Ray's runtime-env agent runs on every Ray node, the controller's included.
    assert "thirdparty_files" not in worker_dockerfile
    dockerignore = (repo_root / ".dockerignore").read_text()
    assert "cluster_configs/*.yaml" in dockerignore
    for tracked_template in ("containers.yaml", "template-ray.yaml", "template-slurm.yaml"):
        assert f"!cluster_configs/{tracked_template}" in dockerignore
    assert "must be built from a normal Git clone" in client_dockerfile
    assert "uv sync --frozen --no-dev\n" in client_dockerfile
    assert "--extra" not in client_dockerfile
    assert "nvflow-project-environments" not in client_dockerfile
    assert "sync-project" not in client_dockerfile
    # HopChain's environment is built after the snapshot, from its lock, keeping
    # the baked version file and a clean tree, and starts offline as users will
    # run it.
    snapshot = client_dockerfile.index("scripts/materialize_git_snapshot.py")
    hopchain = client_dockerfile.index("uv sync --project projects/hopchain --locked --no-dev")
    assert snapshot < hopchain
    assert 'SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVFLOW="$version"' in client_dockerfile
    assert "SETUPTOOLS_SCM_PRETEND_VERSION=" not in client_dockerfile
    assert 'dist_name = "nvflow"' in (repo_root / "pyproject.toml").read_text()
    assert 'test -z "$(git status --porcelain)"' in client_dockerfile
    assert "uv run --project projects/hopchain nvflow version" in client_dockerfile
    assert "scripts/materialize_git_snapshot.py" in client_dockerfile
    assert "tar --null --files-from=/tmp/tracked" in client_dockerfile
    for excluded in (
        ".agents",
        ".codex",
        "tests/golden/recipe_config",
        "tests/test_recipe_config_golden.py",
    ):
        assert f"--exclude {excluded}" in client_dockerfile
    assert "! -name .venv ! -name .baked_commit -exec rm -rf" in client_dockerfile
    assert "ARG PYTHON_VERSION=3.13.14" in client_dockerfile
    assert 'uv python install "${PYTHON_VERSION}"' in client_dockerfile
    assert "COPY --from=builder /opt/python /opt/python" in client_dockerfile
    assert "PYTHON_DEB_VERSION" not in client_dockerfile
    assert "OPENSSH_CLIENT_VERSION" not in client_dockerfile
    assert "GIT_VERSION" not in client_dockerfile
    assert "RSYNC_VERSION" not in client_dockerfile
    assert "CA_CERTIFICATES_VERSION" not in client_dockerfile
    assert "Ray/private aiohttp" not in client_dockerfile
    assert "wandb/bin/wandb-core" not in client_dockerfile

    skills_dockerfile = (repo_root / "dockerfiles" / "Dockerfile.nemo-skills").read_text()
    assert "ARG NEMO_SKILLS_COMMIT=bcf059af55c20a89f797724598f9908d126153e6" in skills_dockerfile
    assert "ARG PYTHON_VERSION=3.13.14" in skills_dockerfile
    assert "'ray[default]==2.58.0'" in skills_dockerfile
    assert "'nemo-run==0.13.0'" in skills_dockerfile
    assert "RUN rm -rf /usr/local /opt/python" in skills_dockerfile
    managed_install = skills_dockerfile.index('uv python install "${PYTHON_VERSION}"')
    unmarked = skills_dockerfile.index("/EXTERNALLY-MANAGED", managed_install)
    assert unmarked < skills_dockerfile.index("python -m ensurepip", managed_install)
    assert "ARG SDP_COMMIT=29b9b1ec0ceaf3ffa441c1d01297371b3f8e11d2" in skills_dockerfile
    assert "pip install git+https://github.com/NVIDIA/NeMo-speech-data-processor" not in (
        skills_dockerfile
    )
    installer, runtime = skills_dockerfile.split("FROM runtime-base AS dependency-installer", 1)[
        1
    ].split("\nFROM runtime-base\n", 1)
    assert "grep -v -x 'numpy==1.26' /tmp/sdp/requirements/main.txt" in installer
    assert "uv pip install --system --no-cache-dir --no-deps /tmp/sdp" in installer
    assert "uv pip install --system --no-cache-dir --torch-backend cpu" in installer
    overrides = skills_dockerfile.split("> /tmp/resolution-overrides.txt", 1)[0].rsplit(
        "RUN printf", 1
    )[1]
    assert "leptonai" not in overrides
    assert "--constraint /tmp/resolution-constraints.txt" in installer
    assert "apt-get install -y --no-install-recommends g++" in installer
    assert "g++" not in runtime
    assert "ENV RAY_USAGE_STATS_ENABLED=0" in runtime
    assert "assert version('torch').endswith('+cpu')" in runtime
    assert "assert not cuda, cuda" in runtime
    assert "python3.10" not in skills_dockerfile
    for obsolete_override in (
        "wandb-core-builder",
        "WANDB_CORE_COMMIT",
        "starlette>=1.3.1",
        "lxml>=6.1.0",
        "aiohttp>=3.14.3",
        "GitPython>=3.1.58",
        "datamodel-code-generator>=0.64.0",
        "ray_dist.jar",
        "CVE floors",
    ):
        assert obsolete_override not in skills_dockerfile

    rl_dockerfile = (repo_root / "dockerfiles" / "Dockerfile.nemo-rl").read_text()
    assert "ARG NEMO_RL_COMMIT=e96fe9e4eac6f58497b75c3657aa35cbe64c9cbb" in rl_dockerfile
    assert "ARG NEMO_GYM_COMMIT=0696332a70bef6c33c8d99777fb04706b9b0cdf6" in rl_dockerfile
    assert "\nFROM nemo-rl-base\n" in rl_dockerfile
    assert (
        'LABEL org.opencontainers.image.base.name="https://github.com/NVIDIA-NeMo/RL@${NEMO_RL_COMMIT}"'
        in rl_dockerfile
    )
    gym_swap = "ADD --keep-git-dir=true https://github.com/NVIDIA-NeMo/Gym.git#${NEMO_GYM_COMMIT} ${GYM_SRC}"
    gym_smoke = (
        'RUN "${GYM_VENV}/bin/python" -c "import nemo_gym" && "${GYM_VENV}/bin/gym" --version'
    )
    assert gym_swap in rl_dockerfile
    assert (
        rl_dockerfile.index(gym_swap)
        < rl_dockerfile.index(gym_smoke)
        < rl_dockerfile.index('"${GYM_VENV}/bin/gym" env prefetch')
    )
    assert "apt-get upgrade" not in rl_dockerfile
    assert "ray_dist.jar" not in rl_dockerfile

    container_matrix = (repo_root / "cluster_configs" / "containers.yaml").read_text()
    assert "<YOUR_REGISTRY>/nvflow-nemo-rl:e96fe9e" in container_matrix
    assert "<YOUR_REGISTRY>/nvflow-nemo-gym:12dc756" in container_matrix
    assert "nvcr.io/nvidia/nemo-rl" not in container_matrix
    assert "nvcr.io/nvidia/nemo-gym" not in container_matrix
    assert "nvflow-nemo-skills:v1.2.0" in container_matrix
    assert "<YOUR_REGISTRY>/nvflow-worker:v1.2.0" in container_matrix
    assert "nvflow-vllm:v0.32.0" in container_matrix
    assert "nvflow-sglang:v0.5.17-ray2.58.0" in container_matrix

    slurm_template = (repo_root / "cluster_configs" / "template-slurm.yaml").read_text()
    ray_template = (repo_root / "cluster_configs" / "template-ray.yaml").read_text()
    for image_identity in (
        "e96fe9e",
        "12dc756",
        "v0.32.0",
        "v0.5.17-ray2.58.0",
    ):
        assert image_identity in slurm_template
        assert image_identity in ray_template
    assert "nemo-skills-v1.2.0.sqsh" in slurm_template
    assert "nvflow-v1.2.0.sqsh" in slurm_template
    assert "nvflow-nemo-skills:v1.2.0" in ray_template
    assert "expected_image: nvflow-worker:v1.2.0" in ray_template
    assert "nvflow-nemo-rl:e96fe9e" in ray_template
    assert "nvflow-nemo-gym:12dc756" in ray_template
    for template in (slurm_template, ray_template):
        assert any(line.strip().startswith("sglang:") for line in template.splitlines())

    scan_images = (repo_root / "ci" / "trivy-images.txt").read_text()
    assert "nvflow-nemo-rl:e96fe9e" in scan_images
    assert "nvflow-nemo-gym:12dc756" in scan_images
    assert "nvcr.io/nvidia/" not in scan_images
    assert "nvflow-nemo-skills:v1.2.0" in scan_images
    assert "nvflow-vllm:v0.32.0" in scan_images
    assert "nvflow-sglang:v0.5.17-ray2.58.0" in scan_images

    build_guide = (repo_root / "dockerfiles" / "docker_instructions.md").read_text()
    assert "-f dockerfiles/Dockerfile.nemo-rl" not in build_guide
    assert "-f dockerfiles/Dockerfile.nemo-gym" not in build_guide
    assert "scripts/build_images.sh nemo-skills nemo-rl nemo-gym vllm-0-32-0" in build_guide
    assert "-airgap" not in build_guide

    bake = (repo_root / "docker-bake.hcl").read_text()
    assert "-airgap" not in bake
    gym = bake.split('target "nemo-gym" {', 1)[1].split("\n}", 1)[0]
    assert 'dockerfile = "dockerfiles/Dockerfile.nemo-gym"' in gym
    assert 'nemo-gym-base = "target:nemo-gym-base"' in gym
    assert '"${REGISTRY}/nvflow-nemo-gym:${substr(NEMO_GYM_COMMIT, 0, 7)}"' in gym
    rl = bake.split('target "nemo-rl" {', 1)[1].split("\n}", 1)[0]
    assert 'dockerfile = "dockerfiles/Dockerfile.nemo-rl"' in rl
    assert 'nemo-rl-base = "target:nemo-rl-base"' in rl
    assert "NEMO_GYM_COMMIT = NEMO_GYM_COMMIT" in rl
    assert '"${REGISTRY}/nvflow-nemo-rl:${substr(NEMO_RL_COMMIT, 0, 7)}"' in rl
    for base, repository, ref_arg in (
        ("nemo-gym-base", "Gym", "GYM_GIT_REF = NEMO_GYM_COMMIT"),
        ("nemo-rl-base", "RL", "NRL_GIT_REF = NEMO_RL_COMMIT"),
    ):
        upstream = " ".join(bake.split(f'target "{base}" {{', 1)[1].split("\n}", 1)[0].split())
        commit = "NEMO_GYM_COMMIT" if repository == "Gym" else "NEMO_RL_COMMIT"
        assert (
            f'context = "https://github.com/NVIDIA-NeMo/{repository}.git#${{{commit}}}"' in upstream
        )
        assert 'dockerfile = "docker/Dockerfile"' in upstream
        assert 'target = "release"' in upstream
        assert ref_arg in upstream
    assert 'default = "e96fe9e4eac6f58497b75c3657aa35cbe64c9cbb"' in bake
    assert 'default = "0696332a70bef6c33c8d99777fb04706b9b0cdf6"' in bake
    groups = bake.split('target "_multiarch"', 1)[0]
    for group in ('group "v1_2"', 'group "workers"'):
        targets = groups.split(group, 1)[1].split("}", 1)[0]
        assert '"nemo-rl"' in targets
        assert '"nemo-gym"' in targets
        assert '"nvflow-worker"' in targets

    for gemma_config in (
        "gemma3_1b_it.yaml",
        "gemma3_4b_it.yaml",
        "gemma3_27b_it.yaml",
    ):
        config_text = (
            repo_root / "projects" / "finance" / "workflows" / "sft" / gemma_config
        ).read_text()
        assert "automodel_cfg:" in config_text
        assert "dtensor_cfg" not in config_text
        assert "_v2" not in config_text

    vllm_dockerfile = (repo_root / "dockerfiles" / "Dockerfile.vllm").read_text()
    for pin in (
        "ARG CUDA_IMAGE=nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:",
        "ARG VLLM_VERSION=0.32.0",
        "ARG PYTHON_VERSION=3.13.14",
        "ARG RAY_VERSION=2.58.0",
        "ARG CUPY_VERSION=14.0.1",
        "FROM ghcr.io/astral-sh/uv:0.12.9@sha256:",
    ):
        assert pin in vllm_dockerfile
    assert "FROM vllm/vllm-openai" not in vllm_dockerfile
    assert "add-apt-repository" not in vllm_dockerfile
    assert "UV_PYTHON_INSTALL_DIR=/opt/python uv python install" in vllm_dockerfile
    final_stage = vllm_dockerfile.split("\nFROM ${CUDA_IMAGE}", 1)[1]
    shared_layers_end = final_stage.index('uv python install "${PYTHON_VERSION}"')
    for version_arg in (
        "TARGETARCH",
        "VLLM_VERSION",
        "RAY_VERSION",
        "CUPY_VERSION",
        "FLASHINFER_VERSION",
    ):
        assert final_stage.index(f"\nARG {version_arg}\n") > shared_layers_end
    assert "COPY dockerfiles/requirements/vllm-${VLLM_VERSION}-${TARGETARCH}.txt" in vllm_dockerfile
    assert '"https://wheels.vllm.ai/${VLLM_COMMIT}/${wheel}"' in vllm_dockerfile
    assert vllm_dockerfile.count("sha256sum -c -") == 2
    assert '"flashinfer-cubin==${FLASHINFER_VERSION}"' in vllm_dockerfile
    assert '"flashinfer-jit-cache==${FLASHINFER_VERSION}+${cuda_index}"' in vllm_dockerfile
    assert '"nvidia-cutlass-dsl-libs-cu13==${cutlass}"' in vllm_dockerfile
    assert "vllm.__version__ == '${VLLM_VERSION}'" in vllm_dockerfile
    assert "'cupy-cuda12x' not in installed" in vllm_dockerfile
    assert "import cupy" in vllm_dockerfile
    assert "cupy.cuda.runtime.runtimeGetVersion()" in vllm_dockerfile
    assert "--keep-git-dir" not in vllm_dockerfile
    assert "ray.dashboard.optional_deps" in vllm_dockerfile
    assert "ray.experimental.compiled_dag_ref" in vllm_dockerfile
    assert "RAY_USAGE_STATS_ENABLED=0" in vllm_dockerfile
    assert "platform.python_version() == '${PYTHON_VERSION}'" in vllm_dockerfile
    assert 'ENTRYPOINT ["vllm", "serve"]' in vllm_dockerfile
    for unexpected_override in (
        "VLLM_V1_USE_OUTLINES_CACHE",
        "aiohttp",
        "cryptography",
        "httpx",
        "mcp==",
        "pillow",
        "pyasn1",
        "python-multipart",
        "qwen-vl-utils",
        "ray_dist.jar",
        "Security hardening",
        "starlette",
        "vllm[audio]",
    ):
        assert unexpected_override not in vllm_dockerfile

    assert not (repo_root / "scripts" / "build_vllm_image.sh").exists()
    bake = (repo_root / "docker-bake.hcl").read_text()

    def bake_target_settings(name: str) -> dict[str, str]:
        body = bake.split(f'target "{name}" {{', 1)[1].split("\n}", 1)[0]
        return {
            key.strip(): value.strip()
            for key, value in (line.split("=", 1) for line in body.splitlines() if "=" in line)
        }

    requirements = repo_root / "dockerfiles" / "requirements"
    for version, commit, target_suffix, flashinfer in (
        ("0.32.0", "5df63a7203cdb9328d824a27b682e77c7b9928be", "0-32-0", "0.7.0.post1"),
    ):
        assert commit in bake
        assert f'"${{REGISTRY}}/nvflow-vllm:v{version}"' in bake
        target = bake_target_settings(f"vllm-{target_suffix}")
        assert target["dockerfile"] == '"dockerfiles/Dockerfile.vllm"'
        assert target["VLLM_VERSION"] == f'"{version}"'
        assert target["VLLM_COMMIT"] == f"VLLM_{version.replace('.', '')}_COMMIT"
        assert target["FLASHINFER_VERSION"] == f'"{flashinfer}"'
        for arch in ("AMD64", "ARM64"):
            digest = target[f"VLLM_WHEEL_SHA256_{arch}"].strip('"')
            assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
        lock_input = (requirements / f"vllm-{version}.in").read_text()
        assert f"https://wheels.vllm.ai/{commit}/vllm-{version}-" in lock_input
        for arch in ("amd64", "arm64"):
            pins = set((requirements / f"vllm-{version}-{arch}.txt").read_text().splitlines())
            assert "--extra-index-url https://download.pytorch.org/whl/cu130" in pins
            assert any(line.startswith("#    uv pip compile --no-config ") for line in pins)
            assert {
                "ray==2.58.0",
                "cupy-cuda13x==14.0.1",
                "torch==2.13.0+cu130",
                "nvidia-nccl-cu13==2.30.7",
                f"flashinfer-python=={flashinfer}",
            } <= pins
            assert not any(line.startswith(("vllm==", "vllm @", "cupy-cuda12x")) for line in pins)
    assert not (repo_root / "dockerfiles" / "Dockerfile.vllm-rust").exists()
    assert "vllm-upstream" not in bake
    assert 'platforms = ["linux/amd64", "linux/arm64"]' in bake
    assert "provenance =" not in bake
    assert "sbom =" not in bake
    assert "--provenance=false --sbom=false" in build_guide


def test_sglang_image_uses_official_release_on_nvflow_python() -> None:
    repo_root = Path(__file__).parents[1]
    dockerfile = (repo_root / "dockerfiles" / "Dockerfile.sglang").read_text()
    for pin in (
        "ARG CUDA_IMAGE=nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04@sha256:",
        "ARG SGLANG_VERSION=0.5.17",
        "ARG PYTHON_VERSION=3.13.14",
        "ARG RAY_VERSION=2.58.0",
        "ARG OUTLINES_CORE_VERSION=0.1.26",
        "ARG FLASHINFER_VERSION=0.6.15.post1",
        "ARG RUST_TOOLCHAIN=1.98.1",
        "FROM ghcr.io/astral-sh/uv:0.12.9@sha256:",
    ):
        assert pin in dockerfile
    assert "sglang[all]" not in dockerfile
    assert "lmsysorg/sglang" not in dockerfile
    assert "libnccl" not in dockerfile
    assert "COPY dockerfiles/requirements/sglang-${SGLANG_VERSION}-${TARGETARCH}.txt" in dockerfile
    assert "--no-binary outlines-core" in dockerfile
    assert "--find-links /tmp/wheels -r /tmp/requirements.txt" in dockerfile
    assert "EXTERNALLY-MANAGED" in dockerfile
    assert "RAY_USAGE_STATS_ENABLED=0" in dockerfile
    requirements = repo_root / "dockerfiles" / "requirements"
    lock_input = (requirements / "sglang-0.5.17.in").read_text()
    assert "sglang[http2,tracing]==0.5.17" in lock_input
    assert "cuda-python==13.2.0" in lock_input
    for arch in ("amd64", "arm64"):
        pins = set((requirements / f"sglang-0.5.17-{arch}.txt").read_text().splitlines())
        assert "--extra-index-url https://download.pytorch.org/whl/cu130" in pins
        assert any(line.startswith("#    uv pip compile --no-config ") for line in pins)
        assert {
            "sglang==0.5.17",
            "outlines-core==0.1.26",
            "ray==2.58.0",
            "torch==2.11.0+cu130",
        } <= pins
    assert dockerfile.count("sha256sum -c -") == 2
    for gate in (
        "platform.python_version() == '${PYTHON_VERSION}'",
        "ray.__version__ == '${RAY_VERSION}'",
        "sglang.__version__ == '${SGLANG_VERSION}'",
        "version('outlines-core') == '${OUTLINES_CORE_VERSION}'",
        "torch.version.cuda.startswith('13.')",
        "load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)",
        "pip check",
    ):
        assert gate in dockerfile

    bake = (repo_root / "docker-bake.hcl").read_text()
    target = bake.split('target "sglang-0-5-17" {', 1)[1].split("\n}", 1)[0]
    assert 'dockerfile = "dockerfiles/Dockerfile.sglang"' in target
    assert '"${REGISTRY}/nvflow-sglang:v0.5.17-ray2.58.0"' in target
    assert 'SGLANG_VERSION = "0.5.17"' in target
    build_guide = (repo_root / "dockerfiles" / "docker_instructions.md").read_text()
    assert "`nvflow-sglang:v0.5.17-ray2.58.0`" in build_guide


def test_gpu_image_pip_check_ignores_only_known_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).parents[1]
    cusparselt = "nvidia-cusparselt-cu13 0.8.0 is not supported on this platform"
    nccl = (
        "torch 2.13.0+cu130 has requirement nvidia-nccl-cu13==2.29.7; "
        'platform_system == "Linux", but you have nvidia-nccl-cu13 2.30.7.'
    )
    conflict = "foo 1.0 has requirement bar>=2, but you have bar 1.0."
    for dockerfile, command, known in (
        ("Dockerfile.vllm", "python -m pip check", [cusparselt, nccl]),
        ("Dockerfile.sglang", "pip check", [cusparselt]),
    ):
        reports: list[tuple[list[str], bool]] = [
            ([], True),
            (known, True),
            ([*known, conflict], False),
            ([conflict], False),
        ]
        if nccl not in known:
            reports.append(([nccl], False))
        text = (repo_root / "dockerfiles" / dockerfile).read_text()
        block = []
        for line in text[text.index(f"RUN {command} > /tmp/pipcheck.txt") :].splitlines():
            block.append(line)
            if not line.endswith("\\"):
                break
        script = "\n".join(block).removeprefix("RUN ")
        script = script.replace("/tmp/pipcheck.txt", str(tmp_path / "pipcheck.txt"))
        for report, passes in reports:
            output = "".join(f"{line}\n" for line in report)
            fake = f"{{ printf %s {shlex.quote(output)}; [ {len(report)} -eq 0 ]; }}"
            result = subprocess.run(
                ["sh", "-c", script.replace(command, fake, 1)], capture_output=True, text=True
            )
            assert (result.returncode == 0) is passes, (dockerfile, report, result.stdout)


def test_nemo_rl_required_config_contracts() -> None:
    repo_root = Path(__file__).parents[1]
    workflow_root = repo_root / "projects" / "finance" / "workflows"
    for path in workflow_root.rglob("*.yaml"):
        assert "dtensor_cfg" not in path.read_text(), path

    grpo = OmegaConf.load(workflow_root / "grpo" / "grpo_presets.yaml")
    grpo_policy = grpo.presets["grpo-base"].policy
    generation = grpo_policy.generation
    assert generation.val_temperature == generation.temperature
    assert generation.val_top_p == generation.top_p
    assert generation.val_top_k == generation.top_k
    assert grpo_policy.automodel_cfg.checkpoint == {
        "model_save_format": "safetensors",
        "save_consolidated": "false",
    }

    sft = OmegaConf.load(workflow_root / "sft" / "sft_presets.yaml")
    sft_policy = sft.presets["sft-base"].policy
    sft_checkpoint = sft_policy.automodel_cfg.checkpoint
    assert sft_checkpoint.model_save_format == "safetensors"
    assert sft_checkpoint.save_consolidated == "false"
    for policy in (grpo_policy, sft_policy):
        assert policy.offload_policy_before_refit is False
        assert policy.offload_optimizer_for_refit is True


def test_projects_keep_nvflows_pins_and_the_worker_image_nemo_skills_commit() -> None:
    repo_root = Path(__file__).parents[1]
    root = tomllib.loads((repo_root / "pyproject.toml").read_text())
    root_uv = root["tool"]["uv"]
    nemo_run = next(
        Requirement(value)
        for value in root["project"]["dependencies"]
        if Requirement(value).name == "nemo-run"
    )
    skills_dockerfile = (repo_root / "dockerfiles" / "Dockerfile.nemo-skills").read_text()
    projects = {
        name: tomllib.loads((repo_root / "projects" / name / "pyproject.toml").read_text())
        for name in ("finance", "hopchain", "starter")
    }

    def requirements(settings: dict[str, Any], key: str) -> set[Requirement]:
        return {Requirement(value) for value in settings[key]}

    # uv applies a project's overrides, constraints and sources only when it
    # installs that project, so the starter repeats exactly NVFlow's.
    starter_uv = projects.pop("starter")["tool"]["uv"]
    for key in ("override-dependencies", "constraint-dependencies"):
        assert requirements(starter_uv, key) == requirements(root_uv, key), key
    for project in projects.values():
        project_uv = project["tool"]["uv"]
        # Finance's worker packages and HopChain take Torch from the CPU index.
        assert project_uv["sources"]["torch"] == [
            {
                "index": "pytorch-cpu",
                "marker": (
                    "(platform_machine == 'x86_64' or platform_machine == 'AMD64' "
                    "or platform_machine == 'aarch64') and sys_platform != 'darwin'"
                ),
            }
        ]
        assert requirements(root_uv, "override-dependencies") <= requirements(
            project_uv, "override-dependencies"
        )
        assert requirements(root_uv, "constraint-dependencies") <= requirements(
            project_uv, "constraint-dependencies"
        )
    # NeMo-Skills requires NeMo-Run from git; HopChain keeps the release NVFlow pins.
    finance_uv, hopchain = projects["finance"]["tool"]["uv"], projects["hopchain"]
    assert nemo_run not in requirements(finance_uv, "override-dependencies")
    assert nemo_run in requirements(hopchain["tool"]["uv"], "override-dependencies")
    nemo_skills = next(
        Requirement(value)
        for value in hopchain["project"]["dependencies"]
        if Requirement(value).name == "nemo-skills"
    )
    assert nemo_skills.url is not None
    commit = nemo_skills.url.rsplit("@", 1)[1]
    assert f"ARG NEMO_SKILLS_COMMIT={commit}" in skills_dockerfile


def test_root_lock_excludes_project_packages() -> None:
    repo_root = Path(__file__).parents[1]
    lock = tomllib.loads((repo_root / "uv.lock").read_text())
    locked = {package["name"] for package in lock["package"]}

    assert not {"nvflow-project-finance", "nvflow-project-hopchain", "nvflow-project-starter"} & (
        locked
    )

    subprocess.run(["uv", "lock", "--check"], cwd=repo_root, check=True)
    subprocess.run(
        ["uv", "sync", "--locked", "--dry-run"],
        cwd=repo_root,
        check=True,
    )
