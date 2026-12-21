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
"""NVFlow's server commands and install guard match the NeMo-Skills ones they replaced,
and NeMo-Skills' own servers still plan as services.

Temporary: delete with the nemo-skills extra, once nothing submits through NeMo-Skills.
"""

from __future__ import annotations

import re

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_skills")

from nemo_skills.pipeline.utils.declarative import (  # noqa: E402
    Command,
    CommandGroup,
    HardwareConfig,
)
from nemo_skills.pipeline.utils.exp import install_packages_wrap  # noqa: E402
from nemo_skills.pipeline.utils.scripts import ServerScript  # noqa: E402
from nemo_skills.pipeline.utils.server import get_server_command  # noqa: E402

from nvflow.core.installation import install_once_per_job  # noqa: E402
from nvflow.core.vllm_multi_node import LAUNCHER_MODULE, MP_NODE_ARGS, VLLM_LAUNCHER  # noqa: E402
from nvflow.integrations.model_servers.spec import ModelServer, server_command  # noqa: E402
from nvflow.integrations.nemo_skills import stage_plan_from_jobs  # noqa: E402
from nvflow.integrations.nemo_skills.scripts import BashScript  # noqa: E402

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


@pytest.mark.parametrize("server_type", ["vllm", "sglang"])
@pytest.mark.parametrize("num_nodes", [1, 2])
@pytest.mark.parametrize("num_gpus", [1, 8])
@pytest.mark.parametrize("server_args", ["", "--tensor-parallel-size 8 --served-model-name 'a b'"])
@pytest.mark.parametrize("entrypoint", [None, "python3 /opt/serve.py"])
def test_server_commands(
    server_type: str, num_nodes: int, num_gpus: int, server_args: str, entrypoint: str | None
) -> None:
    theirs, _tasks = get_server_command(
        server_type=server_type,
        num_gpus=num_gpus,
        num_nodes=num_nodes,
        model_path="/models/served",
        cluster_config={"executor": "none"},
        server_port=8123,
        server_args=server_args,
        server_entrypoint=entrypoint,
    )
    if entrypoint is None:
        theirs = theirs.replace(
            f"nemo_skills.inference.server.serve_{server_type}",
            f"{LAUNCHER_MODULE} --server-type {server_type}",
            1,
        )

    assert (
        server_command(
            server_type,
            model_path="/models/served",
            num_gpus=num_gpus,
            num_nodes=num_nodes,
            port=8123,
            server_args=server_args,
            server_entrypoint=entrypoint,
        )
        == theirs
    )


def test_a_multi_node_vllm_on_mp_runs_the_generic_command() -> None:
    arguments = f"--distributed-executor-backend mp {MP_NODE_ARGS}"
    theirs, _tasks = get_server_command(
        server_type="generic",
        num_gpus=4,
        num_nodes=2,
        model_path="/models/large",
        cluster_config={"executor": "none"},
        server_port=8123,
        server_args=arguments,
        server_entrypoint=VLLM_LAUNCHER,
    )

    assert theirs == server_command(
        "generic",
        model_path="/models/large",
        num_gpus=4,
        num_nodes=2,
        port=8123,
        server_args=arguments,
        server_entrypoint=VLLM_LAUNCHER,
    )


@pytest.mark.parametrize("group", [None, 0, 3])
def test_hostname_references(group: int | None) -> None:
    ours = ModelServer(server_type="vllm", model_path="/models/served")
    theirs = BashScript(cmd="true")
    ours.het_group_index = theirs.het_group_index = group

    assert ours.hostname_ref() == theirs.hostname_ref()


def test_installation_guard() -> None:
    ours = install_once_per_job("python3 run.py", "pip install 'extra[all]'")
    theirs = install_packages_wrap("python3 run.py", "pip install 'extra[all]'")

    assert UUID.sub("<UUID>", ours) == UUID.sub("<UUID>", theirs)


def test_a_nemo_skills_server_still_plans_as_a_service() -> None:
    server = ServerScript(
        server_type="vllm",
        model_path="/models/judge",
        cluster_config={"executor": "none"},
        num_gpus=8,
        num_nodes=2,
    )
    server.nvflow_readiness = "files:/logs/host,/logs/port"
    group = CommandGroup(
        commands=[
            Command(script=server, container="vllm", name="judge"),
            Command(script=BashScript(cmd="python3 client.py"), container="gym", name="client"),
        ],
        hardware=HardwareConfig(num_gpus=8, num_nodes=2),
        name="judge",
    )
    job = {"name": "collect", "role": "collect-rollouts", "group": group, "dependencies": None}

    (task,) = stage_plan_from_jobs("collect", [job], output_dir="/outputs").tasks

    judge, client = task.commands
    assert (judge.kind, judge.readiness, judge.ray_application) == (
        "service",
        "files:/logs/host,/logs/port",
        False,
    )
    assert (client.kind, client.readiness, client.ray_application) == ("command", None, True)
    del server.nvflow_readiness
    with pytest.raises(ValueError, match="nvflow_readiness"):
        stage_plan_from_jobs("collect", [job], output_dir="/outputs")
