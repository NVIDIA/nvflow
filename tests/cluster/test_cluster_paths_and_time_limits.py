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
"""Container paths mapped to cluster paths, and job time limits per partition."""

from __future__ import annotations

from datetime import timedelta

import pytest

from nvflow.cluster.paths import cluster_mounts, cluster_path, is_mounted_path
from nvflow.cluster.time_limits import nemo_rl_time_limit, parse_slurm_time, slurm_time_limit

CONFIG = {"executor": "slurm", "mounts": ["/lustre/project:/workspace", "/hf-cache:/hf"]}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/workspace/outputs/a.jsonl", "/lustre/project/outputs/a.jsonl"),
        ("/lustre/project/outputs/a.jsonl", "/lustre/project/outputs/a.jsonl"),
        ("/nemo_run/code/projects/finance", "/nemo_run/code/projects/finance"),
        (None, None),
    ],
)
def test_container_paths_map_to_the_cluster_paths_mounted_there(
    path: str | None, expected: str | None
) -> None:
    assert cluster_path(CONFIG, path) == expected


def test_mounts_match_by_string_prefix() -> None:
    assert cluster_path(CONFIG, "/workspace2/outputs") == "/lustre/project2/outputs"


def test_a_path_outside_every_mount_is_an_error() -> None:
    with pytest.raises(ValueError, match="Could not find a mount path for the file path `/data`"):
        cluster_path(CONFIG, "/data")


def test_without_containers_a_path_is_the_same_on_both_sides() -> None:
    assert cluster_path({"executor": "none"}, "/data") == "/data"


def test_mounts_resolve_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRATCH", "/scratch/me")
    monkeypatch.setenv("CACHE_ROOT", "/cache")
    config = {"executor": "slurm", "mounts": ["$SCRATCH/out:/out", "{CACHE_ROOT}:/cache"]}

    assert cluster_mounts(config) == ["/scratch/me/out:/out", "/cache:/cache"]
    assert is_mounted_path(config, "/out/rollouts.jsonl")
    assert is_mounted_path(config, "/nemo_run/code/nvflow")
    assert not is_mounted_path(config, "/scratch/me/out")


@pytest.mark.parametrize("mount", ["/no-colon", "/a:/b:ro", ":/b", "{NVFLOW_UNSET_MOUNT}:/b"])
def test_a_malformed_mount_is_an_error(mount: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVFLOW_UNSET_MOUNT", raising=False)

    with pytest.raises(ValueError):
        cluster_mounts({"mounts": [mount]})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("30", timedelta(minutes=30)),
        ("30:15", timedelta(minutes=30, seconds=15)),
        ("4:00:00", timedelta(hours=4)),
        ("2-04", timedelta(days=2, hours=4)),
        ("2-04:30", timedelta(days=2, hours=4, minutes=30)),
        ("2-04:30:15", timedelta(days=2, hours=4, minutes=30, seconds=15)),
        ("01:02:03:04", timedelta(days=1, hours=2, minutes=3, seconds=4)),
    ],
)
def test_slurm_and_nemo_rl_time_formats_parse(value: str, expected: timedelta) -> None:
    assert parse_slurm_time(value) == expected


def test_an_unknown_time_format_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unsupported Slurm time format"):
        parse_slurm_time("1:2:3:4:5")


def test_a_time_limit_comes_from_the_partition_then_the_default() -> None:
    config = {"partition": "batch", "timeouts": {"batch": "04:00:00", "short": "00:10:00"}}

    assert slurm_time_limit(config, None) == "0-03:45:00"
    assert slurm_time_limit(config, "batch", with_save_delay=False) == "0-04:00:00"
    assert nemo_rl_time_limit(config, "batch") == "00:03:45:00"
    assert slurm_time_limit(config, "short") == "0-00:10:00"
    assert slurm_time_limit(config, "interactive", with_save_delay=False) == "100-00:00:00"
    assert slurm_time_limit({**config, "default_timeout": "1-00"}, "interactive") == "0-23:45:00"
