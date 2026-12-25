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
"""The model servers NVFlow starts in a job, and the planned commands beside them."""

from __future__ import annotations

import pytest

from nvflow.core.vllm_multi_node import LAUNCHER_MODULE
from nvflow.integrations.model_servers.spec import ModelServer
from nvflow.integrations.nemo_gym.job_scripts import make_bash_script


def test_a_server_runs_nvflows_launcher_and_tells_clients_where_it_runs() -> None:
    server = ModelServer(server_type="sglang", model_path="/models/judge", num_gpus=2, port=9000)

    assert f"python3 -m {LAUNCHER_MODULE} --server-type sglang " in server.inline
    assert "    --num_gpus 2     --num_nodes 1     --port 9000 " in server.inline
    assert server.hostname_ref() == "${SLURM_MASTER_NODE:-127.0.0.1}"
    server.het_group_index = 2
    assert server.hostname_ref() == "${SLURM_MASTER_NODE_HET_GROUP_2:-localhost}"


def test_a_server_without_a_port_takes_one() -> None:
    assert 1024 <= ModelServer(server_type="vllm", model_path="/models/policy").port <= 65535


@pytest.mark.parametrize(
    ("server_type", "entrypoint", "message"),
    [
        ("trtllm", None, "NVFlow serves vllm, sglang, generic models, not 'trtllm'"),
        ("generic", None, "needs a server_entrypoint"),
    ],
)
def test_a_server_nvflow_cannot_start_is_refused(
    server_type: str, entrypoint: str | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ModelServer(server_type=server_type, model_path="/models/m", server_entrypoint=entrypoint)


def test_a_planned_command_installs_once_per_job_before_it_runs() -> None:
    script = make_bash_script("python3 analyze.py", installation_command="pip install extra")

    assert script.cmd == "python3 analyze.py"
    assert isinstance(script.inline, str)
    assert script.inline.endswith("fi && python3 analyze.py")
    assert "if pip install extra; then" in script.inline
    assert make_bash_script("python3 analyze.py").inline == "python3 analyze.py"
