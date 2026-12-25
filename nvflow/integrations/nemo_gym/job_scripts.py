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
"""Shared NeMo-Gym job-script builders."""

import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from nvflow.cluster.paths import CONTAINER_CODE_DIR, is_mounted_path
from nvflow.core.code_root import CODE_ROOT_TOKEN
from nvflow.core.installation import install_once_per_job
from nvflow.core.node_address import NODE_ADDRESS_COMMAND
from nvflow.core.vllm_multi_node import MP_NODE_ARGS, VLLM_LAUNCHER
from nvflow.integrations.model_servers.serve import server_environment
from nvflow.integrations.model_servers.spec import ModelServer

from .operation_config import parse_server_environment
from .shell_snippets import SHELL_FIND_FREE_PORT, SHELL_READ_PORT_FILE
from .vllm_judge import build_vllm_server_args, vllm_serve_overrides

_DYNAMIC_PORT_TOKEN = "__NVFLOW_DYNAMIC_PORT__"


@dataclass(kw_only=True)
class JobScript:
    """One command of a planned job; a builder may give its text once the job is placed.

    ``inline`` is what runs: *cmd*, after the *installation_command* when there is one,
    which the job's processes run once between them.
    """

    cmd: str = ""
    installation_command: str | None = None
    inline: str | Callable[[], str] = field(default="", init=False)
    # The heterogeneous group the command runs in, set once its job's groups are placed.
    het_group_index: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        command = self.inline or self.cmd
        if self.installation_command:
            command = _installing_first(command, self.installation_command)
        self.inline = command

    def set_inline(self, command: str | Callable[[], str]) -> None:
        self.inline = command


def _installing_first(
    command: str | Callable[[], str], installation_command: str
) -> str | Callable[[], str]:
    if callable(command):
        return lambda: install_once_per_job(command(), installation_command)
    return install_once_per_job(command, installation_command)


def __getattr__(name: str) -> Any:
    # Saved NeMo-Run experiments name the Slurm engine's script class by this module.
    if name == "BashScript":
        from nvflow.integrations.nemo_skills.scripts import BashScript

        return BashScript
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _vllm_port_file(log_dir: str, role: str, job_label: str = "") -> str:
    """Return the port file a supplied-Ray service publishes for readiness."""
    suffix = f"_{job_label}" if job_label else ""
    return f"{log_dir}/.vllm_port_{role}{suffix}.txt"


def _vllm_host_file(log_dir: str, role: str, job_label: str = "") -> str:
    """Return the host file a supplied-Ray service publishes for readiness."""
    suffix = f"_{job_label}" if job_label else ""
    return f"{log_dir}/.vllm_host_{role}{suffix}.txt"


def _slurm_vllm_port_file(log_dir: str, role: str, job_label: str = "") -> str:
    """Return the direct-Slurm port file, unique to one run of one Slurm job.

    The client reads the first file it finds, so no run may find an earlier
    run's file: ``$SLURM_JOB_ID`` separates jobs, and ``$SLURM_RESTART_COUNT``
    the runs of a requeued job, which keeps its ID.
    """
    suffix = f"_{job_label}" if job_label else ""
    return f"{log_dir}/.vllm_port_{role}{suffix}_${{SLURM_JOB_ID}}_${{SLURM_RESTART_COUNT:-0}}.txt"


def server_exit_file(log_dir: str, role: str, job_label: str) -> str:
    """Return the file a server's step writes when the server exits, for one run of one job."""
    return f"{log_dir}/.vllm_exit_{role}_{job_label}_${{SLURM_JOB_ID:-}}_${{SLURM_RESTART_COUNT:-0}}.txt"


def _wrap_server_with_dynamic_port(
    script: ModelServer,
    role: str,
    log_dir: str,
    job_label: str,
) -> None:
    """Replace the hardcoded port in *script* with runtime-dynamic allocation.

    Wraps the server's inline command so that at runtime on the compute node:
      1. ``find_free_port()`` probes for an available port
      2. The port is written to a port file (shared filesystem)
      3. ``sed`` replaces the hardcoded port in the original command
    """
    port_file = _vllm_port_file(log_dir, role, job_label)
    host_file = _vllm_host_file(log_dir, role, job_label)
    slurm_port_file = _slurm_vllm_port_file(log_dir, role, job_label)
    hardcoded = str(script.port)
    port_argument = f"--port {hardcoded}"
    if port_argument not in script.inline:
        raise ValueError(
            f"Server command does not contain expected port argument {port_argument!r}"
        )
    original_inline = script.inline.replace(
        port_argument,
        f"--port {_DYNAMIC_PORT_TOKEN}",
        1,
    )
    wrapped = (
        f"{SHELL_FIND_FREE_PORT}\n"
        f"VLLM_PORT=$(find_free_port)\n"
        'if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then\n'
        f'    mkdir -p "{log_dir}" || exit 1\n'
        f'    rm -f "{port_file}" "{host_file}"\n'
        f'    echo "$VLLM_PORT" > "{port_file}" || exit 1\n'
        f"    VLLM_HOST=$({NODE_ADDRESS_COMMAND})\n"
        f'    [ -n "$VLLM_HOST" ] || VLLM_HOST=$(hostname)\n'
        f'    printf \'%s\\n\' "$VLLM_HOST" > "{host_file}" || exit 1\n'
        "else\n"
        f'    echo "[dynamic-port] {role} vLLM using port $VLLM_PORT (node ${{SLURM_NODEID:-0}})"\n'
        f'    if [ "${{SLURM_NODEID:-0}}" = "0" ]; then\n'
        f'        echo "$VLLM_PORT" > "{slurm_port_file}"\n'
        "    fi\n"
        "fi\n"
        f"ORIG_CMD=$(cat <<'__NVFLOW_VLLM_CMD__'\n"
        f"{original_inline}\n"
        f"__NVFLOW_VLLM_CMD__\n"
        f")\n"
        f'eval "$(echo "$ORIG_CMD" | sed "s/{_DYNAMIC_PORT_TOKEN}/$VLLM_PORT/g")"\n'
    )
    script.set_inline(wrapped)
    object.__setattr__(
        script,
        "nvflow_readiness",
        f"files:{host_file},{port_file}",
    )


class ServerAddress(NamedTuple):
    """A managed server whose host and port a client reads."""

    # Prefix of the <variable>_HOST and <variable>_PORT the client sets.
    variable: str
    label: str
    role: str
    job_label: str
    # The server's direct-Slurm hostname reference.
    host: str


def _read_server_addresses(log_dir: str, servers: Sequence[ServerAddress]) -> str:
    """Build bash preamble that sets ``<variable>_HOST`` and ``<variable>_PORT`` per server.

    Direct Slurm reads each server's port file and takes its hostname reference;
    supplied Ray reads the host each service publishes instead. Returns an empty
    string without servers.
    """
    if not servers:
        return ""
    ray_lines = []
    slurm_lines = []
    for variable, label, role, job_label, host in servers:
        ray_port = _vllm_port_file(log_dir, role, job_label)
        ray_host = _vllm_host_file(log_dir, role, job_label)
        slurm_port = _slurm_vllm_port_file(log_dir, role, job_label)
        ray_lines += [
            f'    {variable}_PORT=$(read_port_file "{ray_port}" "{label} vLLM" 300)',
            f'    {variable}_HOST=$(read_port_file "{ray_host}" "{label} vLLM host" 300)',
        ]
        slurm_lines += [
            f'    {variable}_PORT=$(read_port_file "{slurm_port}" "{label} vLLM" 300)',
            f'    {variable}_HOST="{host}"',
        ]
    return (
        "\n".join(
            [
                SHELL_READ_PORT_FILE,
                'if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then',
                *ray_lines,
                "else",
                *slurm_lines,
                "fi",
            ]
        )
        + "\n"
    )


def make_server_script(
    vllm_cfg: dict[str, Any],
    cluster_config: dict,
    *,
    role: str = "policy",
    server_type: str = "vllm",
    log_dir: str = "",
    job_label: str = "",
    environment: Mapping[str, Any] | None = None,
) -> ModelServer:
    if "num_gpus" not in vllm_cfg:
        raise ValueError("vLLM config must specify 'num_gpus'")
    if vllm_cfg.get("hf_config_overrides") and server_type != "vllm":
        raise ValueError(f"hf_config_overrides is supported only for vLLM, not {server_type}")

    overrides = vllm_serve_overrides(vllm_cfg)
    num_nodes = vllm_cfg.get("server_nodes", 1)
    entrypoint = vllm_cfg.get("server_entrypoint")
    server_args = build_vllm_server_args(overrides)
    # A multi-node vLLM server starts a Ray cluster; the generic type runs NVFlow's
    # launcher on each node as is, which the mp backend needs.
    multi_node_without_ray = (
        server_type == "vllm"
        and num_nodes > 1
        and overrides.get("distributed_executor_backend") == "mp"
        and entrypoint is None
    )
    model_path = vllm_cfg["model_path"]
    if (
        model_path.startswith("/")
        and cluster_config["executor"] != "none"
        and not is_mounted_path(cluster_config, model_path)
    ):
        raise ValueError(f"The path '{model_path}' is not mounted. Check cluster config.")
    script = ModelServer(
        server_type="generic" if multi_node_without_ray else server_type,
        model_path=model_path,
        num_gpus=vllm_cfg["num_gpus"],
        num_nodes=num_nodes,
        server_args=f"{server_args} {MP_NODE_ARGS}" if multi_node_without_ray else server_args,
        server_entrypoint=VLLM_LAUNCHER if multi_node_without_ray else entrypoint,
    )

    inline = script.inline.replace(CONTAINER_CODE_DIR, CODE_ROOT_TOKEN)
    if environment:
        inline = f"{_exports(environment)} && {inline}"
    script.set_inline(inline)

    if log_dir:
        _wrap_server_with_dynamic_port(script, role, log_dir, job_label)

    return script


def _exports(environment: Mapping[str, Any]) -> str:
    """Return shell exports of a server's environment, with every value kept literal."""
    parse_server_environment(environment, "vllm_serve_env_vars")
    return " && ".join(
        f"export {name}={shlex.quote(value)}"
        for name, value in sorted(server_environment(environment).items())
    )


def make_bash_script(
    bash_cmd: str,
    *,
    installation_command: str | None = None,
) -> JobScript:
    return JobScript(cmd=bash_cmd, installation_command=installation_command)
