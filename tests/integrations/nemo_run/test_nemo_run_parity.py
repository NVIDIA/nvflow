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
"""NVFlow's NeMo-Run tasks match what NeMo-Skills built under NVFlow's patches.

Temporary: delete with the nemo-skills extra, once nothing submits through NeMo-Skills.
"""

from __future__ import annotations

import contextlib
import random
import re
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_skills")

import nemo_skills.pipeline.run_cmd as skills_run_cmd  # noqa: E402
import nemo_skills.pipeline.utils.cluster as skills_cluster  # noqa: E402
import nemo_skills.pipeline.utils.declarative as skills_declarative  # noqa: E402
import nemo_skills.pipeline.utils.exp as skills_exp  # noqa: E402
import nemo_skills.pipeline.utils.mounts as skills_mounts  # noqa: E402
import yaml  # noqa: E402

from nvflow.cluster import files as cluster_files  # noqa: E402
from nvflow.cluster import target_tunnel  # noqa: E402
from nvflow.execution.engines import slurm as slurm_engine  # noqa: E402
from nvflow.integrations.nemo_run import executors, experiments  # noqa: E402
from nvflow.integrations.nemo_run.experiments import SlurmGroup, SlurmStep  # noqa: E402
from nvflow.integrations.nemo_skills import slurm as sbatch  # noqa: E402
from nvflow.integrations.nemo_skills.commands import wrap_arguments  # noqa: E402
from nvflow.integrations.nemo_skills.scripts import BashScript  # noqa: E402

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
CLUSTER: dict[str, Any] = {
    "executor": "slurm",
    "account": "acct",
    "partition": "batch",
    "cpu_partition": "cpu",
    "job_name_prefix": "nvflow-",
    "timeouts": {"batch": "04:00:00", "cpu": "01:00:00"},
    "ssh_tunnel": {"host": "login.example", "user": "me", "job_dir": "/jobs"},
    "mounts": ["/lustre/work:/workspace", "/lustre/hf:/hf"],
    "env_vars": ["HF_HOME=/hf", "WANDB_PROJECT", "PYTHONPATH=$PYTHONPATH:/extra"],
    "extra_sbatch_args": ["--qos=normal", "--exclusive"],
    "containers": {"vllm": "vllm-image", "skills": "skills-image", "sandbox": "sandbox-image"},
}


@pytest.fixture(autouse=True)
def _nvflow_submission(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from nvflow.project import ProjectResolver
    from nvflow.project.packaging import project_submission

    for name in ("WANDB_PROJECT", "PYTHONPATH", "HF_TOKEN", "NVIDIA_API_KEY", "NGC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WANDB_PROJECT", "parity")
    monkeypatch.setenv("PYTHONPATH", "/launcher")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-parity")
    sbatch._reset_for_tests()
    sbatch.apply_sbatch_args_autopatch()
    try:
        with (
            project_submission(ProjectResolver().resolve_reference("starter")),
            sbatch.job_comment("nvflow,stage=parity"),
        ):
            yield
    finally:
        sbatch._reset_for_tests()
        skills_cluster._get_tunnel_cached.cache_clear()
        experiments.CODE_REUSE.clear()


def _executor_view(executor: Any) -> dict[str, Any]:
    details = executor.job_details
    srun_args = [
        "--container-env=" + ",".join(sorted(arg.split("=", 1)[1].split(",")))
        if arg.startswith("--container-env=")
        else arg
        for arg in executor.srun_args
    ]
    return {
        **{
            name: getattr(executor, name)
            for name in (
                "account",
                "partition",
                "nodes",
                "ntasks_per_node",
                "container_image",
                "container_mounts",
                "time",
                "additional_parameters",
                "gpus_per_node",
                "dependencies",
                "dependency_type",
                "heterogeneous",
                "exclusive",
                "ray_template",
                "wait_time_for_group_job",
                "monitor_group_job_wait_time",
                "poll_estimated_start_time",
            )
        },
        "srun_args": srun_args,
        "env_vars": dict(sorted(executor.env_vars.items())),
        "logs": (
            details.job_name,
            details.folder,
            str(details.stdout),
            str(details.srun_stdout),
            details.ls_term,
            getattr(details, "ray_log_prefix", None),
        ),
        "tunnel": id(executor.tunnel),
        "packager": (type(executor.packager).__name__, executor.packager.destination),
    }


@pytest.mark.parametrize(
    ("overrides", "arguments"),
    [
        ({}, {"gpus_per_node": 8, "nodes": 2}),
        ({}, {"gpus_per_node": 0, "nodes": 1, "overlap": True}),
        ({}, {"gpus_per_node": None, "nodes": 1, "partition": "batch"}),
        ({"disable_gpus_per_node": True, "mail_type": "FAIL"}, {"gpus_per_node": 4, "nodes": 1}),
        ({"dependency_type": "afterany"}, {"gpus_per_node": 8, "nodes": 1, "with_ray": True}),
        (
            {},
            {
                "gpus_per_node": 8,
                "nodes": 1,
                "sbatch_kwargs": {"time": "0-01:00:00", "dependency_type": "after", "qos": "x"},
                "dependencies": ["slurm:///1/master/0", "slurm:///2/master/0"],
            },
        ),
    ],
)
def test_executors(overrides: dict[str, Any], arguments: dict[str, Any]) -> None:
    config = {**CLUSTER, **overrides}
    common = {
        "container": "nemo-rl-image",
        "job_name": "sft-training",
        "log_dir": "/workspace/logs",
        "partition": arguments.get("partition"),
        "sbatch_kwargs": arguments.get("sbatch_kwargs"),
        "dependencies": arguments.get("dependencies"),
        "overlap": arguments.get("overlap", False),
        "with_ray": arguments.get("with_ray", False),
        "ray_template": "ray.sub.j2" if arguments.get("with_ray") else None,
    }
    theirs = skills_exp.get_executor(
        cluster_config=config,
        num_nodes=arguments["nodes"],
        tasks_per_node=1,
        gpus_per_node=arguments["gpus_per_node"],
        **common,
    )
    ours = executors.slurm_executor(
        config,
        nodes=arguments["nodes"],
        tasks_per_node=1,
        gpus_per_node=arguments["gpus_per_node"],
        **common,
    )

    assert _executor_view(ours) == _executor_view(theirs)


@pytest.mark.parametrize(
    "config",
    [
        CLUSTER,
        {**CLUSTER, "required_env_vars": ["REQUIRED=1", "WANDB_PROJECT"]},
        {**CLUSTER, "env_vars": ["NGC_API_KEY=explicit", "HF_HOME=/hf"]},
        {**CLUSTER, "required_env_vars": ["NOT_SET_ANYWHERE"]},
        {**CLUSTER, "env_vars": ["UNSET_VALUE=$NOT_SET_ANYWHERE"]},
        {**CLUSTER, "env_vars": ["A=B=C"]},
    ],
)
def test_job_environments(config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    monkeypatch.delenv("UNSET_VALUE", raising=False)

    def outcome(function: Any) -> Any:
        try:
            return dict(sorted(function(config).items()))
        except ValueError as error:
            return type(error).__name__

    assert outcome(executors.job_environment) == outcome(skills_cluster.get_env_variables)


def test_the_hugging_face_token_file_supplies_hf_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub.constants

    token = tmp_path / "token"
    token.write_text("hf-file-token\n", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", str(token))

    assert (
        executors.job_environment(CLUSTER)["HF_TOKEN"]
        == skills_cluster.get_env_variables(CLUSTER)["HF_TOKEN"]
        == "hf-file-token"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"num_gpus": 8, "num_nodes": 2, "with_ray": True, "ray_template": "ray.sub.j2"},
        {"num_gpus": None, "num_nodes": 1},
        {"num_gpus": 0, "num_nodes": 1, "installation_command": "pip install extra"},
        {"num_gpus": 4, "num_nodes": 1, "task_name": "x" * 140},
    ],
)
def test_tasks(arguments: dict[str, Any]) -> None:
    arguments = {"task_name": "sft-training", **arguments}

    def added(add: Any, config: dict[str, Any]) -> tuple[str, Any, dict[str, Any]]:
        calls: list[Any] = []
        exp = types.SimpleNamespace(add=lambda *args, **kwargs: calls.append((args, kwargs)))
        random.seed(7)
        add(
            exp,
            cmd="python train.py",
            cluster_config=config,
            container="nemo-rl-image",
            log_dir="/workspace/logs",
            task_dependencies=["job-1"],
            **arguments,
        )
        [((script,), options)] = calls
        executor = options.pop("executor")
        return (
            UUID.sub("<UUID>", script.inline),
            script.metadata,
            {**options, **_executor_view(executor)},
        )

    assert added(experiments.add_slurm_task, dict(CLUSTER)) == added(
        skills_exp.add_task, dict(CLUSTER)
    )


@pytest.mark.parametrize(
    "env_vars",
    [["WANDB_PROJECT"], ["HF_HOME=/not/mounted"]],
)
def test_a_cluster_without_a_mounted_hf_home_is_refused(env_vars: list[str]) -> None:
    config = {**CLUSTER, "env_vars": env_vars}
    task: dict[str, Any] = {
        "cmd": "true",
        "task_name": "t",
        "cluster_config": config,
        "container": "c",
        "log_dir": "/workspace/logs",
    }
    refusals = [
        lambda: experiments.add_slurm_task(types.SimpleNamespace(add=print), **task),
        lambda: skills_exp.add_task(types.SimpleNamespace(add=print), **task),
        lambda: experiments.check_hf_home(config),
        lambda: skills_declarative.Pipeline(name="p", cluster_config=config, jobs=[{"name": "j"}]),
    ]
    messages = set()
    for refuse in refusals:
        with pytest.raises(RuntimeError) as error:
            refuse()
        messages.add(str(error.value).split("\n")[0])

    assert len(messages) == 1


def _group(name: str, steps: list[tuple[str, str, bool]], **hardware: Any) -> SlurmGroup:
    return SlurmGroup(
        name=name,
        steps=tuple(
            SlurmStep(command, CLUSTER["containers"][container], spans)
            for command, container, spans in steps
        ),
        **hardware,
    )


JOBS = {
    "one step": [_group("prepare", [("python prepare.py", "skills", False)], partition="cpu")],
    "a server listed after its client": [
        _group(
            "judge",
            [
                ("python client.py", "skills", False),
                ("vllm serve", "vllm", True),
                ("sandbox", "sandbox", False),
            ],
            nodes=2,
            gpus_per_node=8,
            sbatch_kwargs={"exclusive": True, "dependency_type": "after"},
        )
    ],
    "two servers": [
        _group(
            "judges",
            [
                ("python client.py", "skills", False),
                ("vllm serve a", "vllm", True),
                ("vllm serve b", "vllm", True),
            ],
            nodes=2,
            gpus_per_node=8,
            tasks_per_node=None,
        )
    ],
    "heterogeneous": [
        _group(
            "server",
            [("vllm serve", "vllm", True)],
            nodes=2,
            gpus_per_node=8,
            sbatch_kwargs={"exclusive": True},
        ),
        _group(
            "client",
            [("python client.py", "skills", False), ("sandbox", "sandbox", False)],
            nodes=1,
            gpus_per_node=0,
            partition="cpu",
            account="other",
        ),
    ],
}


def _their_group(group: SlurmGroup) -> Any:
    names = {image: name for name, image in CLUSTER["containers"].items()}
    return skills_declarative.CommandGroup(
        commands=[
            skills_declarative.Command(
                script=BashScript(cmd=step.command, span_group_nodes=step.spans_group),
                container=names[step.container],
                name=f"step-{index}",
            )
            for index, step in enumerate(group.steps)
        ],
        hardware=skills_declarative.HardwareConfig(
            partition=group.partition,
            account=group.account,
            num_gpus=group.gpus_per_node,
            num_nodes=group.nodes,
            num_tasks=group.tasks_per_node,
            sbatch_kwargs=group.sbatch_kwargs,
        ),
        name=group.name,
        log_dir="/workspace/logs",
    )


def _reuse_earlier_code() -> None:
    from nemo_run.core.execution.slurm import get_packaging_job_key

    tunnel = target_tunnel(CLUSTER)
    packaged = types.SimpleNamespace(dst_path="/jobs/earlier/code")
    experiments.CODE_REUSE[experiments.cluster_key(tunnel)] = types.SimpleNamespace(
        _id="earlier",
        _title="earlier",
        tunnels={
            tunnel.key: types.SimpleNamespace(
                packaging_jobs={get_packaging_job_key("earlier", "nemo-run"): packaged}
            )
        },
    )


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reused-code"])
@pytest.mark.parametrize("after_jobs", [None, ["slurm:///1/master/0"]], ids=["", "after"])
@pytest.mark.parametrize("shape", JOBS)
def test_jobs(shape: str, after_jobs: list[str] | None, reuse: bool) -> None:
    groups = JOBS[shape]
    if reuse:
        _reuse_earlier_code()

    def added(add: Any) -> dict[str, Any]:
        calls: list[Any] = []
        add(types.SimpleNamespace(add=lambda *args, **kwargs: calls.append((args, kwargs))))
        [((scripts,), options)] = calls
        many = options.pop("executor")
        single = not isinstance(many, list)
        scripts = [scripts] if single else scripts
        many = [many] if single else many
        return {
            "single": single,
            "scripts": [(script.inline, script.entrypoint, script.metadata) for script in scripts],
            "executors": [_executor_view(executor) for executor in many],
            "shared packager": [executor.packager is many[0].packager for executor in many],
            "code": [executor.packager.symlink_from_remote_dir for executor in many],
            "het_group_indices": getattr(many[0], "het_group_indices", None),
            **options,
        }

    ours = added(
        lambda exp: experiments.add_slurm_job(
            exp,
            groups=groups,
            cluster_config=CLUSTER,
            log_dir="/workspace/logs",
            dependencies=["job-0"],
            after_jobs=after_jobs,
        )
    )
    pipeline = skills_declarative.Pipeline(name="p", cluster_config=CLUSTER, jobs=[{"name": "j"}])
    theirs = added(
        lambda exp: pipeline._plan_and_add_job(
            exp,
            [_their_group(group) for group in groups],
            CLUSTER,
            internal_deps=["job-0"],
            external_deps=after_jobs,
            heterogeneous=len(groups) > 1,
        )
    )

    assert ours == theirs


COMMANDS: dict[str, dict[str, Any]] = {
    "on a CPU": {},
    "on GPUs": {
        "num_gpus": 8,
        "num_nodes": 2,
        "num_tasks": 2,
        "partition": "batch",
        "account": "other",
    },
    "with sbatch options": {
        "time_min": "00:30:00",
        "qos": "high",
        "exclusive": True,
        "sbatch_kwargs": {"dependency_type": "afterany", "qos": "low"},
    },
    "with sbatch options as JSON": {"sbatch_kwargs": '{"exclusive": true}'},
    "creating its log folder": {"check_mounted_paths": True},
    "logging to a cluster path": {"log_dir": "/lustre/work/logs"},
    "creating a cluster log folder": {"log_dir": "/lustre/work/logs", "check_mounted_paths": True},
    "after other experiments": {"run_after": ["earlier", "missing"]},
    "with dependent jobs": {"dependent_jobs": 2},
    "packaging fresh code": {"reuse_code": False},
    "without an HF_HOME check": {"skip_hf_home_check": True},
    "installing packages first": {"installation_command": "pip install extra"},
}


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reused-code"])
@pytest.mark.parametrize("options", COMMANDS.values(), ids=COMMANDS)
def test_commands(
    options: dict[str, Any], reuse: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dict(CLUSTER)
    if options.get("skip_hf_home_check"):
        config["env_vars"] = ["WANDB_PROJECT"]
    (tmp_path / "parity.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    parameters = {
        "cluster": "parity",
        "config_dir": str(tmp_path),
        "expname": "command",
        "command": "python run.py --flag 1\n",
        "container": "skills",
        "log_dir": "/workspace/logs",
        "run_after": None,
        "num_gpus": 0,
        "num_nodes": 1,
        "num_tasks": 1,
        **options,
    }
    remote: list[Any] = []

    def handles(name: str, **_kwargs: Any) -> list[str]:
        return [] if name == "missing" else [f"slurm:///{name}/master/0"]

    monkeypatch.setattr(experiments, "experiment_handles", handles)
    monkeypatch.setattr(skills_exp, "get_exp_handles", handles)
    monkeypatch.setattr(
        experiments,
        "create_cluster_directories",
        lambda _config, paths: remote.append(("mkdir", list(paths))),
    )
    monkeypatch.setattr(
        skills_mounts,
        "create_remote_directory",
        lambda paths, _config: remote.append(("mkdir", list(paths))),
    )
    for module in (experiments, cluster_files):
        monkeypatch.setattr(
            module,
            "check_remote_mount_directories",
            lambda paths, _config, **_kwargs: remote.append(("check", list(paths))),
        )

    def submitted(submit: Any) -> list[Any]:
        calls: list[Any] = []

        def add(*args: Any, **kwargs: Any) -> str:
            calls.append((args, kwargs))
            return f"task-{len(calls)}"

        exp = types.SimpleNamespace(add=add)

        @contextlib.contextmanager
        def experiment(*_args: Any, **_kwargs: Any) -> Iterator[Any]:
            yield exp

        monkeypatch.setattr(experiments, "slurm_experiment", experiment)
        monkeypatch.setattr(experiments, "run_slurm_experiment", lambda *_args: None)
        monkeypatch.setattr(skills_run_cmd, "get_exp", experiment)
        monkeypatch.setattr(skills_run_cmd, "run_exp", lambda *_args, **_kwargs: None)
        experiments.CODE_REUSE.clear()
        if reuse:
            _reuse_earlier_code()
        remote.clear()
        random.seed(7)
        try:
            submit()
        except ValueError as error:
            return [str(error), list(remote)]
        jobs = []
        for (script,), added in calls:
            executor = added.pop("executor")
            jobs.append(
                (
                    UUID.sub("<UUID>", script.inline),
                    script.metadata,
                    added,
                    _executor_view(executor),
                    executor.packager.symlink_from_remote_dir,
                )
            )
        return [jobs, list(remote), sorted(experiments.CODE_REUSE)]

    ours = submitted(lambda: slurm_engine._run_command(dict(parameters), excluded_jobs=()))
    theirs = submitted(lambda: skills_run_cmd.run_cmd(ctx=wrap_arguments(""), **parameters))

    assert ours == theirs
