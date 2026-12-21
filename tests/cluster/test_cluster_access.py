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
"""One NeMo-Run tunnel per ssh_tunnel block, shared with NeMo-Skills."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_run")

from nemo_run.core.tunnel.client import LocalTunnel, SSHTunnel  # noqa: E402

from nvflow.cluster import access  # noqa: E402

TUNNEL = {"host": "login.example", "user": "operator", "job_dir": "/jobs", "identity": "/id"}


@pytest.fixture(autouse=True)
def _empty_tunnel_cache() -> Iterator[None]:
    access.clear_tunnel_cache()
    yield
    access.clear_tunnel_cache()


def test_a_launcher_on_the_cluster_runs_commands_locally() -> None:
    tunnel = access.target_tunnel({"executor": "slurm"})

    assert isinstance(tunnel, LocalTunnel)
    assert tunnel.job_dir == ""


def test_equal_ssh_tunnel_blocks_share_one_tunnel_that_connects_on_first_use() -> None:
    first = access.target_tunnel({"ssh_tunnel": dict(TUNNEL)})

    assert isinstance(first, SSHTunnel)
    assert first.session is None
    assert (first.host, first.user, first.job_dir, first.identity, first.port) == (
        "login.example",
        "operator",
        "/jobs",
        "/id",
        None,
    )
    assert access.target_tunnel({"ssh_tunnel": dict(reversed(TUNNEL.items()))}) is first
    assert access.target_tunnel({"ssh_tunnel": {**TUNNEL, "user": "other"}}) is not first
    access.clear_tunnel_cache()
    assert access.target_tunnel({"ssh_tunnel": dict(TUNNEL)}) is not first


@pytest.mark.requires_nemo_skills
def test_nemo_skills_takes_its_tunnels_from_the_same_cache() -> None:
    from nemo_skills.pipeline.utils import cluster as skills_cluster

    from nvflow.integrations.nemo_skills import slurm as sbatch

    config = {"executor": "slurm", "ssh_tunnel": dict(TUNNEL)}
    sbatch._reset_for_tests()
    try:
        sbatch.apply_sbatch_args_autopatch()
        assert skills_cluster.get_tunnel(config) is access.target_tunnel(config)
    finally:
        sbatch._reset_for_tests()

    assert skills_cluster.get_tunnel(config) is not access.target_tunnel(config)
    skills_cluster._get_tunnel_cached.cache_clear()
