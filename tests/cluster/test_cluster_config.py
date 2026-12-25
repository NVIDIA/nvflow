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
"""Cluster configuration loading, its errors, and the warnings a submission prints."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nvflow.cluster import config as config_module
from nvflow.cluster.config import (
    bind_target_config,
    cluster_config_warnings,
    load_target_config,
    read_cluster_config,
)

PROJECT_ROOT = Path(__file__).parents[2]
REMOTE = """\
executor: slurm
ssh_tunnel:
  host: login.example
  user: {user}
  job_dir: {job_dir}
  identity: {identity}
"""


def _write(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _no_configured_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NVFLOW_CONFIG_DIR", "NEMO_SKILLS_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_the_first_configured_folder_holding_the_target_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for folder in ("argument", "nvflow", "legacy", "cwd/cluster_configs"):
        _write(tmp_path / folder, "site", f"executor: none\nsource: {folder}\n")
    monkeypatch.chdir(tmp_path / "cwd")

    assert load_target_config("site")["source"] == "cwd/cluster_configs"
    monkeypatch.setenv("NEMO_SKILLS_CONFIG_DIR", str(tmp_path / "legacy"))
    assert load_target_config("site")["source"] == "legacy"
    monkeypatch.setenv("NVFLOW_CONFIG_DIR", str(tmp_path / "nvflow"))
    assert load_target_config("site")["source"] == "nvflow"
    assert load_target_config("site", config_dir=tmp_path / "argument")["source"] == "argument"


def test_a_configured_folder_under_home_is_found_as_preflight_finds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "configs", "site", "executor: none\nsource: home\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NVFLOW_CONFIG_DIR", "~/configs")

    assert load_target_config("site")["source"] == "home"


def test_a_target_in_no_folder_is_reported_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="Cluster config site not found"):
        load_target_config("site")


def test_ssh_tunnel_takes_the_user_from_the_environment_and_expands_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER", "operator")
    monkeypatch.setenv("JOBS", "/shared/jobs")
    monkeypatch.setenv("KEYS", "/keys")
    text = REMOTE.format(user="null", job_dir="$JOBS/nvflow", identity="${KEYS}/id")

    tunnel = read_cluster_config(_write(tmp_path, "site", text))["ssh_tunnel"]

    assert tunnel == {
        "host": "login.example",
        "user": "operator",
        "job_dir": "/shared/jobs/nvflow",
        "identity": "/keys/id",
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- executor\n", "must contain a YAML mapping"),
        ("account: acct\n", "must set executor"),
        ("executor: slurm\nssh_tunnel: login\n", "ssh_tunnel in .* must be a mapping"),
        (
            REMOTE.format(user="me", job_dir="/jobs", identity="/id") + "  hostname: login\n",
            "unsupported keys hostname",
        ),
        (
            "executor: slurm\nssh_tunnel:\n  user: me\n  job_dir: /jobs\n",
            "ssh_tunnel.host must be set",
        ),
        (
            REMOTE.format(user="me", job_dir="/jobs", identity="$NVFLOW_UNSET_IDENTITY"),
            "SSH identity cannot be resolved",
        ),
        (
            "executor: slurm\nssh_tunnel:\n  host: login\n  user: me\n",
            "job_dir must be provided in the ssh_tunnel",
        ),
        (
            REMOTE.format(user="me", job_dir="jobs", identity="/id"),
            "job_dir in ssh_tunnel must be an absolute",
        ),
        ("executor: slurm\n", "job_dir must be provided in the cluster config"),
        ("executor: slurm\njob_dir: jobs\n", "job_dir must be an absolute path"),
    ],
)
def test_a_configuration_that_cannot_work_fails_on_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    monkeypatch.delenv("NVFLOW_UNSET_IDENTITY", raising=False)

    with pytest.raises(ValueError, match=message):
        read_cluster_config(_write(tmp_path, "site", text))


def test_a_launcher_on_the_cluster_records_experiments_under_job_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    homes: list[str] = []
    monkeypatch.setattr(config_module, "_set_nemorun_home", homes.append)

    read_cluster_config(_write(tmp_path, "local", "executor: slurm\njob_dir: /shared/jobs\n"))
    read_cluster_config(
        _write(tmp_path, "remote", REMOTE.format(user="me", job_dir="/jobs", identity="/id"))
    )

    assert homes == ["/shared/jobs"]


def test_binding_a_configuration_exposes_its_folder_until_the_block_ends(tmp_path: Path) -> None:
    path = _write(tmp_path, "site", "executor: none\n")
    environment = {"NEMO_SKILLS_CONFIG_DIR": "/previous"}
    empty: dict[str, str] = {}

    with bind_target_config(path, environ=environment), bind_target_config(path, environ=empty):
        assert environment["NEMO_SKILLS_CONFIG_DIR"] == str(tmp_path.resolve())
        assert empty["NEMO_SKILLS_CONFIG_DIR"] == str(tmp_path.resolve())

    assert environment == {"NEMO_SKILLS_CONFIG_DIR": "/previous"}
    assert empty == {}


def test_partitions_without_a_time_limit_are_reported_unless_a_default_is_set() -> None:
    config = {"executor": "slurm", "timeouts": {"batch": "04:00:00"}}

    messages = cluster_config_warnings(config, ["batch", "interactive", "cpu"])

    assert [message.split(",")[0] for message in messages] == [
        "timeouts has no entry for partition 'cpu'",
        "timeouts has no entry for partition 'interactive'",
    ]
    assert cluster_config_warnings({**config, "default_timeout": "04:00:00"}, ["cpu"]) == []


def test_only_keys_resembling_a_known_one_are_reported() -> None:
    config = {
        "executor": "slurm",
        "timeouts": {},
        "mount": [],
        "extra_sbatch_arg": [],
        "notes": "kept for operators",
    }

    assert cluster_config_warnings(config, []) == [
        "Cluster config key 'mount' is not used; did you mean 'mounts'?",
        "Cluster config key 'extra_sbatch_arg' is not used; did you mean 'extra_sbatch_args'?",
    ]


def test_the_shipped_slurm_template_raises_no_key_warning() -> None:
    template = PROJECT_ROOT / "cluster_configs" / "template-slurm.yaml"

    assert cluster_config_warnings(yaml.safe_load(template.read_text()), []) == []


def test_container_images_take_launcher_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVFLOW_TEST_IMAGES", "/images")
    path = _write(
        tmp_path,
        "site",
        "executor: none\n"
        "containers:\n  vllm: $NVFLOW_TEST_IMAGES/vllm.sqsh\n  gym: ${NVFLOW_TEST_IMAGES}/gym.sqsh\n"
        "mounts:\n  - $NVFLOW_TEST_IMAGES:/images\n",
    )

    config = read_cluster_config(path)

    assert config["containers"] == {"vllm": "/images/vllm.sqsh", "gym": "/images/gym.sqsh"}
    # Mounts keep their written form; cluster_mounts expands them where they are used.
    assert config["mounts"] == ["$NVFLOW_TEST_IMAGES:/images"]


@pytest.mark.parametrize(
    ("section", "message"),
    [
        (
            "containers:\n  vllm: $NVFLOW_TEST_UNSET/vllm.sqsh\n",
            r"containers\.vllm uses \$NVFLOW_TEST_UNSET,",
        ),
        (
            "mounts:\n  - /data:/data\n  - ${NVFLOW_TEST_UNSET}/x:/x\n",
            r"mounts\[1\] uses \$NVFLOW_TEST_UNSET,",
        ),
        ("containers:\n  vllm: ~/vllm.sqsh\n", r"containers\.vllm starts a path with '~'"),
        ("mounts:\n  - /data:~/data\n", r"mounts\[0\] starts a path with '~'"),
    ],
)
def test_what_jobs_would_receive_unexpanded_stops_the_config_naming_it(
    section: str, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # NeMo-Run quotes container images and mounts in srun, so the cluster's shell
    # never expands them.
    monkeypatch.delenv("NVFLOW_TEST_UNSET", raising=False)
    path = _write(tmp_path, "site", "executor: none\n" + section)

    with pytest.raises(ValueError, match=message):
        read_cluster_config(path)
