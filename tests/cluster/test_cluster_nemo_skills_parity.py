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
"""NVFlow's cluster layer gives the results of the NeMo-Skills functions it replaced.

Temporary: delete with the nemo-skills extra, once nothing submits through NeMo-Skills.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_skills")

from nemo_skills.pipeline.utils import cluster as skills_cluster  # noqa: E402
from nemo_skills.pipeline.utils import mounts as skills_mounts  # noqa: E402

from nvflow.cluster import access, paths, time_limits  # noqa: E402
from nvflow.cluster import config as nvflow_config  # noqa: E402
from nvflow.execution.engines.slurm import _sbatch_kwargs  # noqa: E402
from nvflow.integrations.nemo_skills import slurm as sbatch  # noqa: E402


def _outcome(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[str, Any]:
    try:
        return "value", function(*args, **kwargs)
    except (KeyError, TypeError, ValueError) as error:
        return "error", type(error).__name__


@pytest.fixture
def unpatched_nemo_skills() -> Iterator[None]:
    sbatch._reset_for_tests()
    skills_cluster._get_tunnel_cached.cache_clear()
    access.clear_tunnel_cache()
    yield
    skills_cluster._get_tunnel_cached.cache_clear()
    access.clear_tunnel_cache()


@pytest.mark.parametrize(
    "config",
    [
        {
            "partition": "batch",
            "timeouts": {"batch": "04:00:00", "short": "10", "long": "2-00", "rl": "1:2:3:4"},
        },
        {"partition": "batch", "timeouts": {"batch": "30:00"}, "default_timeout": "1-00:00"},
        {"timeouts": {}},
        {"partition": "batch", "timeouts": {"batch": "1:2:3:4:5"}},
    ],
)
@pytest.mark.parametrize("partition", [None, "batch", "short", "long", "rl", "missing"])
@pytest.mark.parametrize("with_save_delay", [True, False])
def test_time_limits(config: dict, partition: str | None, with_save_delay: bool) -> None:
    for ours, theirs in (
        (time_limits.slurm_time_limit, skills_cluster.get_slurm_timeout_str),
        (time_limits.nemo_rl_time_limit, skills_cluster.get_timeout_str),
    ):
        assert _outcome(ours, config, partition, with_save_delay=with_save_delay) == _outcome(
            theirs, config, partition, with_save_delay=with_save_delay
        )


@pytest.mark.parametrize(
    "config",
    [
        {
            "executor": "slurm",
            "mounts": [
                "/lustre/project:/workspace",
                "/hf-cache:/hf",
                "$PARITY_SCRATCH/out:/out",
                "{PARITY_CACHE}:/cache",
            ],
        },
        {"executor": "none", "mounts": ["/a:/b"]},
        {"executor": "slurm", "mounts": ["/a:/b:ro"]},
        {"executor": "slurm", "mounts": []},
    ],
)
@pytest.mark.parametrize(
    "path",
    [
        "/workspace/x",
        "/workspace2/x",
        "/lustre/project/x",
        "/hf",
        "/out/y",
        "/scratch/parity/out/z",
        "/cache/c",
        "/nemo_run/code/p",
        "/elsewhere",
        None,
    ],
)
def test_path_mapping(config: dict, path: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARITY_SCRATCH", "/scratch/parity")
    monkeypatch.setenv("PARITY_CACHE", "/cache-root")

    assert _outcome(paths.cluster_path, config, path) == _outcome(
        skills_mounts.get_unmounted_path, config, path
    )
    if path is not None:
        assert _outcome(paths.is_mounted_path, config, path) == _outcome(
            skills_mounts.is_mounted_filepath, config, path
        )


@pytest.mark.parametrize(
    "text",
    [
        "executor: slurm\nssh_tunnel:\n  host: login\n  user: null\n"
        "  job_dir: $PARITY_JOBS/nvflow\n  identity: ${PARITY_KEYS}/id\n",
        "executor: slurm\nssh_tunnel:\n  host: login\n  user: me\n  job_dir: /jobs\n"
        "  port: 2222\n  shell: bash\n  pre_command: module load slurm\n",
        "executor: slurm\nssh_tunnel:\n  host: login\n  user: me\n  job_dir: /jobs\n"
        "  identity: $PARITY_UNSET\n",
        "executor: slurm\nssh_tunnel:\n  host: login\n  user: me\n",
        "executor: slurm\nssh_tunnel:\n  host: login\n  user: me\n  job_dir: jobs\n",
        "executor: slurm\njob_dir: /shared/jobs\naccount: acct\n",
        "executor: slurm\naccount: acct\n",
        "executor: slurm\njob_dir: jobs\n",
        "executor: none\ncontainers: {}\n",
    ],
)
def test_reading_a_configuration(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER", "operator")
    monkeypatch.setenv("PARITY_JOBS", "/shared/jobs")
    monkeypatch.setenv("PARITY_KEYS", "/keys")
    monkeypatch.delenv("PARITY_UNSET", raising=False)
    homes: dict[str, list[str]] = {"ours": [], "theirs": []}
    monkeypatch.setattr(nvflow_config, "_set_nemorun_home", homes["ours"].append)
    monkeypatch.setattr(skills_cluster, "set_nemorun_home", homes["theirs"].append)
    path = tmp_path / "site.yaml"
    path.write_text(text, encoding="utf-8")

    assert _outcome(nvflow_config.read_cluster_config, path) == _outcome(
        skills_cluster.read_config, path
    )
    assert homes["ours"] == homes["theirs"]


@pytest.mark.parametrize(
    "text",
    [
        "account: acct\n",
        "executor: slurm\nssh_tunnel:\n  hostname: login\n  user: me\n  job_dir: /jobs\n",
        "executor: slurm\nssh_tunnel:\n  user: me\n  job_dir: /jobs\n",
    ],
)
def test_nvflow_rejects_on_load_what_nemo_skills_rejected_on_first_use(
    text: str, tmp_path: Path
) -> None:
    path = tmp_path / "site.yaml"
    path.write_text(text, encoding="utf-8")

    assert _outcome(nvflow_config.read_cluster_config, path) == ("error", "ValueError")
    assert _outcome(skills_cluster.read_config, path) != ("error", "ValueError")


@pytest.mark.parametrize(
    "folders",
    [("cwd",), ("cwd", "legacy"), ("cwd", "nvflow"), ("cwd", "legacy", "nvflow"), ()],
)
def test_finding_a_named_configuration(
    folders: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locations = {
        "cwd": tmp_path / "cwd" / "cluster_configs",
        "legacy": tmp_path / "legacy",
        "nvflow": tmp_path / "nvflow",
    }
    for name, folder in locations.items():
        folder.mkdir(parents=True)
        if name in folders:
            (folder / "parity-site.yaml").write_text(f"executor: none\nsource: {name}\n")
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.delenv("NVFLOW_CONFIG_DIR", raising=False)
    monkeypatch.delenv("NEMO_SKILLS_CONFIG_DIR", raising=False)
    if "legacy" in folders:
        monkeypatch.setenv("NEMO_SKILLS_CONFIG_DIR", str(locations["legacy"]))
    if "nvflow" in folders:
        monkeypatch.setenv("NVFLOW_CONFIG_DIR", str(locations["nvflow"]))

    def previous_loader(target: str) -> dict:
        directory = os.environ.get("NVFLOW_CONFIG_DIR")
        if directory is None:
            return skills_cluster.get_cluster_config(target)
        return skills_cluster.get_cluster_config(target, config_dir=directory)

    assert _outcome(nvflow_config.load_target_config, "parity-site") == _outcome(
        previous_loader, "parity-site"
    )


@pytest.mark.parametrize(
    "raw", ["", None, "{}", '{"exclusive": true}', {"qos": "high"}, {}, "[]", "not json", 5]
)
def test_reading_sbatch_kwargs(raw: Any) -> None:
    from nemo_skills.pipeline.nemo_rl.grpo import parse_kwargs

    assert _outcome(_sbatch_kwargs, raw) == _outcome(parse_kwargs, raw)


@pytest.mark.usefixtures("unpatched_nemo_skills")
@pytest.mark.parametrize(
    "config",
    [
        {"executor": "slurm", "job_dir": "/jobs"},
        {"executor": "slurm", "ssh_tunnel": {"host": "login", "user": "me", "job_dir": "/j"}},
        {
            "executor": "slurm",
            "ssh_tunnel": {
                "host": "login",
                "user": "me",
                "job_dir": "/j",
                "port": 2222,
                "identity": "/id",
                "shell": "bash",
                "pre_command": "module load slurm",
            },
        },
    ],
)
def test_building_the_tunnel(config: dict) -> None:
    ours, theirs = access.target_tunnel(config), skills_cluster.get_tunnel(config)
    fields = ("job_dir", "host", "user", "port", "identity", "shell", "pre_command")

    assert type(ours) is type(theirs)
    assert {name: getattr(ours, name, None) for name in fields} == {
        name: getattr(theirs, name, None) for name in fields
    }
