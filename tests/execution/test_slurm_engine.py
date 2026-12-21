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
"""Direct-Slurm engine regression tests."""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nvflow.execution import (
    CommandPlan,
    DependencyPlan,
    ResolvedTarget,
    ResourceRequest,
    ServicePlan,
    TargetBinding,
    TaskPlan,
)
from nvflow.execution.contracts import SLURM_GROUP_JOBS, ExecutionGraph, StageExecution
from nvflow.execution.engines.base import ActiveJob, JobListing
from nvflow.execution.engines.slurm import (
    DirectSlurmEngine,
    _apply_resources,
    _clean_stale_experiments,
    _clear_service_readiness,
    _disable_requeue,
    _gpus_per_node,
    _grouped_handles,
    _grouped_task,
    _job_groups,
    _prepare_log_dirs,
    _submission_order,
    _submit_command,
    _warn_about_cluster_config,
)


def _job(
    task_id: str,
    container: str = "nemo-gym",
    *,
    after: tuple[str, ...] = (),
    gpus: int = 0,
    command: str = "true",
    grouped: bool = True,
    stage: str = "checks",
    log_dir: str | None = None,
) -> TaskPlan:
    name = task_id.split(".")[0]
    return TaskPlan(
        task_id=task_id,
        stage=stage,
        name=task_id,
        operation="command",
        commands=(CommandPlan(command, container, runtime_role=container),),
        resources=(ResourceRequest(gpus_per_node=gpus),),
        dependencies=tuple(DependencyPlan(upstream) for upstream in after),
        parameters={
            "expname": f"run-{name}",
            "log_dir": log_dir or f"/out/checks/{name}/logs",
            SLURM_GROUP_JOBS: grouped,
        },
    )


def test_a_chain_in_one_container_runs_as_one_job() -> None:
    tasks = (
        _job("render.0"),
        _job("collect.0", after=("render.0",)),
        _job("split.0", after=("collect.0",)),
    )

    [group] = _job_groups(tasks)
    job = _grouped_task(group)

    assert (job.task_id, job.stage, job.dependencies) == ("split.0", "checks", ())
    assert job.parameters == {
        "expname": "run-split",
        "log_dir": "/out/checks/render/logs",
        "slurm_cleanup_experiments": (),
    }


def test_a_grouped_job_never_logs_into_a_folder_no_task_declared() -> None:
    # A native Gym rollout refuses to run when its output folder has a logs folder.
    analyze = _job("analyze.0", log_dir="/out/generation/jobs/job-1-analyze-rollouts/logs")
    parse = _job("parse.0", after=("analyze.0",), log_dir="/out/generation/parse-logs")

    [group] = _job_groups((analyze, parse))

    assert _grouped_task(group).parameters["log_dir"] == (
        "/out/generation/jobs/job-1-analyze-rollouts/logs"
    )


def test_a_grouped_jobs_handle_is_filed_under_every_stage_it_ran() -> None:
    groups = _job_groups((_job("render.0"), _job("split.0", after=("render.0",))))

    handles = _grouped_handles({"run-split": ("slurm://41",)}, groups)

    assert handles == {"run-split": ("slurm://41",), "run-render": ("slurm://41",)}


def test_jobs_split_at_image_hardware_and_stage_changes_fan_out_and_unmarked_tasks() -> None:
    tasks = (
        _job("clean.0", "nemo-skills"),
        _job("embed.0", "vllm", after=("clean.0",), gpus=1),
        _job("judge.0", after=("embed.0",)),
        _job("left.0", after=("judge.0",)),
        _job("right.0", after=("judge.0",)),
        _job("manual.0", after=("right.0",), grouped=False),
        _job("report.0", after=("left.0",), stage="report"),
    )

    assert [[task.task_id for task in group] for group in _job_groups(tasks)] == [
        ["clean.0"],
        ["embed.0"],
        ["judge.0"],
        ["left.0"],
        ["right.0"],
        ["manual.0"],
        ["report.0"],
    ]


def test_the_engine_counts_the_jobs_each_stage_submits() -> None:
    implementation = {
        "kind": "project",
        "name": "my_project.stage:ChecksStage",
        "contract_version": None,
        "provider": "my_project",
        "platform": {"distribution": "nvflow", "version": "1.2.0", "source": "git:platform"},
    }
    graph = ExecutionGraph(
        execution_version=1,
        project="starter",
        workflow="checks",
        target="cluster",
        engine="slurm",
        target_fingerprint="sha256:target",
        stages=(
            StageExecution(
                stage="checks",
                tasks=(
                    _job("render.0"),
                    _job("split.0", after=("render.0",)),
                    _job("embed.0", "vllm", after=("split.0",), gpus=1),
                ),
                implementation=implementation,
            ),
            StageExecution(
                stage="report",
                tasks=(_job("report.0", after=("embed.0",), stage="report"),),
                implementation=implementation,
            ),
        ),
    )

    assert DirectSlurmEngine().jobs_per_stage(graph) == {"checks": 2, "report": 1}


def test_a_grouped_job_runs_each_command_in_its_own_shell_until_one_fails() -> None:
    commands = (
        "echo one",
        "if true; then echo two; exit 0; fi; echo skipped",
        "export SEEN=1; echo three",
        'echo "four${SEEN:-}"; set -e; false; echo kept-going',
        "echo five",
    )
    tasks = tuple(
        _job(f"step{index}.0", command=command, after=(f"step{index - 1}.0",) if index else ())
        for index, command in enumerate(commands)
    )
    [group] = _job_groups(tasks)

    result = subprocess.run(
        ["bash", "-c", _grouped_task(group).commands[0].command],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    output = [line for line in result.stdout.splitlines() if not line.startswith("NVFlow stage")]
    assert output == ["one", "two", "three", "four"]


def test_planned_gpu_count_replaces_an_explicit_none() -> None:
    parameters: dict[str, object] = {"num_gpus": None}

    _apply_resources(parameters, (ResourceRequest(gpus_per_node=0),))

    assert parameters["num_gpus"] == 0


def _slurm_status(
    rows: tuple[tuple[str, ...], ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[JobListing, list[str]]:
    """Return the jobs the engine lists from a queue that reports *rows*, and its commands."""
    commands: list[str] = []

    class Tunnel:
        def run(self, command: str, hide: bool):
            commands.append(command)
            return SimpleNamespace(stdout="".join("\x1f".join(row) + "\n" for row in rows))

    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _name: {"ssh_tunnel": {"host": "login"}},
    )
    monkeypatch.setattr("nvflow.cluster.launcher_is_remote", lambda _config: True)
    monkeypatch.setattr("nvflow.cluster.target_tunnel", lambda _config: Tunnel())
    target = ResolvedTarget(
        binding=TargetBinding.resolve("cluster"),
        engine="slurm",
        fingerprint="sha256:target",
        source_path=tmp_path / "cluster.yaml",
    )
    return DirectSlurmEngine().active_jobs(target), commands


@pytest.mark.requires_nemo
def test_slurm_status_reads_the_users_queue_through_the_target_tunnel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label = "nvflow,workflow=demo:eval/small,stage=model-a,experiment=eval-model-a-bench"
    rows = (
        # In squeue's own order: one labeled job, two components of a heterogeneous job of
        # which only the first reports the label, and an unlabeled job whose name and
        # command contain "|".
        ("20302316+1", "PENDING", "0:00", "batch", "1", "1", "gres/gpu:h100:4", "acct", "76449")
        + ("N/A", "(None)", "(null)", "job-0-judge-1", "(null)"),
        ("19352777", "PENDING", "0:00", "cpu", "1", "4", "N/A", "acct", "1")
        + ("N/A", "(Dependency)", "bash -c 'a | b'", "prepare|data", "(null)"),
        ("20302316+0", "PENDING", "0:00", "batch", "1", "1", "gres/gpu:h100:4", "acct", "76449")
        + ("N/A", "(None)", "(null)", "job-0-policy-0", label),
        ("19352776", "RUNNING", "4:03", "batch", "2", "16", "gres/gpu:8", "acct", "76452")
        + ("2026-10-15T16:00:00", "node[01-02]", "(null)", "answer_generation-rs0-chunk0", label),
    )

    listing, commands = _slurm_status(rows, tmp_path, monkeypatch)

    assert commands == [
        "squeue --me --noheader '--format=%i\x1f%T\x1f%M\x1f%P\x1f%D\x1f%C\x1f%b"
        "\x1f%a\x1f%Q\x1f%S\x1f%R\x1f%o\x1f%j\x1f%k'"
    ]
    labeled: dict[str, Any] = {
        "workflow": "demo:eval/small",
        "stage": "model-a",
        "experiment": "eval-model-a-bench",
    }
    pending: dict[str, Any] = {
        "reason": "None",
        "nodes": 1,
        "gpus_per_node": 4,
        "cpus": 1,
        "account": "acct",
        "priority": 76449,
    }
    assert listing.jobs == (
        ActiveJob(
            "19352776",
            "answer_generation-rs0-chunk0",
            "RUNNING",
            "4:03",
            "batch",
            **labeled,
            reason="node[01-02]",
            nodes=2,
            gpus_per_node=8,
            cpus=16,
            start="2026-10-15T16:00:00",
            account="acct",
            priority=76452,
        ),
        ActiveJob(
            "19352777",
            "prepare|data",
            "PENDING",
            "0:00",
            "cpu",
            reason="Dependency",
            nodes=1,
            cpus=4,
            account="acct",
            priority=1,
        ),
        ActiveJob("20302316+0", "job-0-policy-0", "PENDING", "0:00", "batch", **labeled, **pending),
        ActiveJob("20302316+1", "job-0-judge-1", "PENDING", "0:00", "batch", **labeled, **pending),
    )
    assert listing.unreachable == {}


@pytest.mark.requires_nemo
def test_slurm_status_labels_an_unlabeled_job_as_the_jobs_submitted_with_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def label(name: str) -> str:
        return f"nvflow,workflow=demo:grpo/{name},stage=training,experiment={name}"

    exemption = '{"OccupiedIdleGPUsJobReaper":{"exemptIdleTimeMins":"120"}}'
    queued = ("PENDING", "0:00", "batch", "1", "4", "gres/gpu:4", "acct", "1", "N/A", "(None)")
    rows = (
        # A GRPO job whose comment is the cluster's exemption, and the judge submitted with
        # it; a labeled cleanup job and an unlabeled job, neither with a batch script; and a
        # folder whose jobs carry different labels.
        ("1", *queued, "/jobs/rl/rl_1/nemo-run_sbatch.sh", "rl-grpo-0", exemption),
        ("2", *queued, "/jobs/rl/rl_1/nemo-run_1_sbatch.sh", "rl-judge-0", label("rl")),
        ("3", *queued, "(null)", "rl-judge-cleanup-0", label("rl")),
        ("4", *queued, "(null)", "interactive", "(null)"),
        ("5", *queued, "/jobs/mixed/mixed_1/nemo-run_sbatch.sh", "a-0", label("a")),
        ("6", *queued, "/jobs/mixed/mixed_1/nemo-run_1_sbatch.sh", "b-0", label("b")),
        ("7", *queued, "/jobs/mixed/mixed_1/nemo-run_2_sbatch.sh", "grpo-0", exemption),
    )

    listing, _ = _slurm_status(rows, tmp_path, monkeypatch)

    assert [(job.job_id, job.workflow, job.stage, job.experiment) for job in listing.jobs] == [
        ("1", "demo:grpo/rl", "training", "rl"),
        ("2", "demo:grpo/rl", "training", "rl"),
        ("3", "demo:grpo/rl", "training", "rl"),
        ("4", None, None, None),
        ("5", "demo:grpo/a", "training", "a"),
        ("6", "demo:grpo/b", "training", "b"),
        ("7", None, None, None),
    ]


def test_slurm_status_lists_jobs_in_submission_order() -> None:
    job_ids = ["123_[5-10]", "1000+1", "99", "123_4", "1000+0", "1000"]

    assert sorted(job_ids, key=_submission_order) == [
        "99",
        "123_4",
        "123_[5-10]",
        "1000",
        "1000+0",
        "1000+1",
    ]


@pytest.mark.parametrize(
    ("tres", "gpus"),
    [
        ("gres/gpu:4", 4),
        ("gres:gpu:4", 4),
        ("gres/gpu:h100:8", 8),
        ("gres/gpu:3090:2", 2),
        ("gres/gpu=8", 8),
        ("gres/gpu:4(IDX:0-3)", 4),
        ("gres/shard:2,gres/gpu:4", 4),
        ("gres/gpumem:40G", None),
        ("gres/gpu:0", 0),
        ("N/A", None),
        ("(null)", None),
    ],
)
def test_slurm_status_reads_gpus_per_node_from_every_tres_form(tres: str, gpus: int | None) -> None:
    assert _gpus_per_node(tres) == gpus


def _task(*names: str) -> TaskPlan:
    return TaskPlan(
        task_id="stage.main",
        stage="stage",
        name="stage",
        operation="test",
        parameters={"slurm_cleanup_experiments": names},
    )


def test_declared_stale_experiments_are_removed_locally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "experiments"
    stale = root / "stale"
    retained = root / "retained"
    stale.mkdir(parents=True)
    retained.mkdir()
    (stale / "cached-script.sh").write_text("old", encoding="utf-8")

    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _cluster: {"job_dir": str(tmp_path)},
    )
    monkeypatch.setattr(
        "nvflow.cluster.launcher_is_remote",
        lambda _config: False,
    )

    _clean_stale_experiments((_task("stale", "stale"),), cluster="test")

    assert not stale.exists()
    assert retained.is_dir()


def test_cleanup_rejects_path_like_experiment_names() -> None:
    with pytest.raises(ValueError, match="safe basenames"):
        _clean_stale_experiments((_task("../other-run"),), cluster="test")


@pytest.mark.requires_nemo
def test_declared_stale_experiments_use_remote_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []

    class Tunnel:
        def run(self, command: str, *, hide: bool) -> None:
            assert hide is True
            commands.append(command)

    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _cluster: {
            "ssh_tunnel": {
                "job_dir": "/remote/jobs",
            }
        },
    )
    monkeypatch.setattr(
        "nvflow.cluster.launcher_is_remote",
        lambda _config: True,
    )
    monkeypatch.setattr(
        "nvflow.cluster.target_tunnel",
        lambda _config: Tunnel(),
    )

    _clean_stale_experiments((_task("stage-one", "stage-two"),), cluster="test")

    assert commands == [
        "rm -rf -- /remote/jobs/experiments/stage-one /remote/jobs/experiments/stage-two"
    ]


def _logged_task(task_id: str, **parameters: Any) -> TaskPlan:
    return TaskPlan(
        task_id=task_id,
        stage="stage",
        name=task_id,
        operation="test",
        parameters=parameters,
    )


def _mounted_target(monkeypatch: pytest.MonkeyPatch, host_root: str, *, remote: bool) -> None:
    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _cluster: {"executor": "slurm", "mounts": [f"{host_root}:/workspace/outputs"]},
    )
    monkeypatch.setattr(
        "nvflow.cluster.launcher_is_remote",
        lambda _config: remote,
    )


@pytest.mark.requires_nemo
def test_every_slurm_log_folder_is_created_through_the_tunnel_before_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []

    class Tunnel:
        def run(self, command: str, *, hide: bool, warn: bool) -> SimpleNamespace:
            commands.append(command)
            folders = command.count("mkdir -p")
            return SimpleNamespace(stdout="\n".join(f"{index}:Y" for index in range(folders)))

    _mounted_target(monkeypatch, "/remote/out", remote=True)
    monkeypatch.setattr("nvflow.cluster.target_tunnel", lambda _config: Tunnel())

    _prepare_log_dirs(
        (
            _logged_task("convert", log_dir="/workspace/outputs/run/hf_models/convert-logs"),
            _logged_task(
                "collect", group_log_dirs={"collect": "/workspace/outputs/eval/logs", "other": None}
            ),
            _logged_task("train", slurm={"log_dir": "/workspace/outputs/run/logs"}),
            _logged_task("analyze", log_dir="/workspace/outputs/eval/logs"),
        ),
        cluster="test",
    )

    [command] = commands
    assert command.count("mkdir -p") == 3
    for folder in (
        "/remote/out/run/hf_models/convert-logs",
        "/remote/out/eval/logs",
        "/remote/out/run/logs",
    ):
        assert f"mkdir -p -- {folder} " in command


@pytest.mark.requires_nemo
def test_a_log_folder_slurm_cannot_write_stops_the_submission_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Tunnel:
        def run(self, command: str, *, hide: bool, warn: bool) -> SimpleNamespace:
            return SimpleNamespace(stdout="0:Y\n1:N")

    _mounted_target(monkeypatch, "/remote/out", remote=True)
    monkeypatch.setattr("nvflow.cluster.target_tunnel", lambda _config: Tunnel())

    with pytest.raises(RuntimeError, match="/remote/out/closed/logs$"):
        _prepare_log_dirs(
            (
                _logged_task("open", log_dir="/workspace/outputs/open/logs"),
                _logged_task("closed", log_dir="/workspace/outputs/closed/logs"),
            ),
            cluster="test",
        )


@pytest.mark.requires_nemo
def test_a_log_folder_under_a_folder_without_permissions_stops_a_local_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root ignores folder permissions")
    closed = tmp_path / "closed"
    closed.mkdir()
    closed.chmod(0o000)
    _mounted_target(monkeypatch, str(tmp_path), remote=False)

    try:
        with pytest.raises(RuntimeError, match=f"{closed}/logs$"):
            _prepare_log_dirs(
                (
                    _logged_task("open", log_dir="/workspace/outputs/open/logs"),
                    _logged_task("closed", log_dir="/workspace/outputs/closed/logs"),
                ),
                cluster="test",
            )
    finally:
        closed.chmod(0o755)
    assert (tmp_path / "open" / "logs").is_dir()


def test_tasks_without_log_folders_leave_the_target_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_target_config(_cluster: str) -> dict[str, Any]:
        raise AssertionError("the target was read")

    monkeypatch.setattr("nvflow.cluster.load_target_config", load_target_config)

    _prepare_log_dirs((_logged_task("plain"),), cluster="test")


def _service_task(readiness: str) -> TaskPlan:
    return TaskPlan(
        task_id="stage.judge",
        stage="stage",
        name="judge",
        operation="service",
        services=(
            ServicePlan(
                name="judge",
                task_id="stage.judge",
                readiness=readiness,
                consumer_task_id="stage.policy",
            ),
        ),
    )


@pytest.mark.requires_nemo
def test_a_services_leftover_readiness_files_are_removed_locally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = tmp_path / "judge_host.txt"
    leftover.write_text("old-host:8000\n", encoding="utf-8")
    unrelated = tmp_path / "train.jsonl"
    unrelated.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _cluster: {"executor": "none"},
    )
    monkeypatch.setattr(
        "nvflow.cluster.launcher_is_remote",
        lambda _config: False,
    )

    _clear_service_readiness(
        (
            _service_task(f"files:{leftover},{tmp_path / 'never-written.txt'}"),
            _service_task("after_start"),
            _task(),
        ),
        cluster="test",
    )

    assert not leftover.exists()
    assert unrelated.is_file()


@pytest.mark.requires_nemo
def test_a_services_readiness_files_are_removed_on_the_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []

    class Tunnel:
        def run(self, command: str, *, hide: bool) -> None:
            assert hide is True
            commands.append(command)

    monkeypatch.setattr(
        "nvflow.cluster.load_target_config",
        lambda _cluster: {"executor": "slurm", "mounts": ["/lustre/runs:/workspace/runs"]},
    )
    monkeypatch.setattr(
        "nvflow.cluster.launcher_is_remote",
        lambda _config: True,
    )
    monkeypatch.setattr(
        "nvflow.cluster.target_tunnel",
        lambda _config: Tunnel(),
    )

    _clear_service_readiness(
        (
            _service_task("files:/workspace/runs/grpo/judge_host_0.txt"),
            _service_task("files:/workspace/runs/grpo/judge_host_1.txt"),
        ),
        cluster="test",
    )

    assert commands == [
        "rm -f -- /lustre/runs/grpo/judge_host_0.txt /lustre/runs/grpo/judge_host_1.txt"
    ]


@pytest.mark.requires_nemo
@pytest.mark.parametrize("first_exited", [0, 1])
def test_requeueing_is_turned_off_for_each_job_through_the_tunnel_or_warned_about(
    first_exited: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[str] = []
    warnings: list[str] = []

    class Tunnel:
        def run(self, command: str, *, hide: bool, warn: bool) -> SimpleNamespace:
            assert (hide, warn) == (True, True)
            commands.append(command)
            exited = first_exited if len(commands) == 1 else 0
            return SimpleNamespace(exited=exited, stderr="Access/permission denied")

    monkeypatch.setattr("nvflow.cluster.launcher_is_remote", lambda _config: True)
    monkeypatch.setattr("nvflow.cluster.target_tunnel", lambda _config: Tunnel())
    monkeypatch.setattr("nvflow.core.console.warning", warnings.append)

    _disable_requeue(["2459012", "2459013"], {})

    assert commands == [
        "scontrol update JobId=2459012 Requeue=0",
        "scontrol update JobId=2459013 Requeue=0",
    ]
    assert warnings == (
        ["Slurm job 2459012 stays requeueable: Access/permission denied"] if first_exited else []
    )


@pytest.mark.parametrize(
    "failure",
    [FileNotFoundError("scontrol"), subprocess.TimeoutExpired(["scontrol"], 30)],
    ids=["no-scontrol", "timeout"],
)
def test_a_local_requeue_update_that_cannot_run_is_a_warning(
    failure: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []

    def run(*_args: Any, **_kwargs: Any) -> None:
        raise failure

    monkeypatch.setattr("nvflow.cluster.launcher_is_remote", lambda _config: False)
    monkeypatch.setattr("nvflow.execution.engines.slurm.subprocess.run", run)
    monkeypatch.setattr("nvflow.core.console.warning", warnings.append)

    _disable_requeue(["2459012", "2459013"], {})

    assert [warning.split(":")[0] for warning in warnings] == [
        "Slurm job 2459012 stays requeueable",
        "Slurm job 2459013 stays requeueable",
    ]


def test_each_partition_without_a_time_limit_is_warned_about_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    config = {
        "executor": "slurm",
        "partition": "batch",
        "cpu_partition": "cpu",
        "timeouts": {"batch": "04:00:00"},
        "timeout": {"cpu": "04:00:00"},
    }
    monkeypatch.setattr("nvflow.cluster.load_target_config", lambda _cluster: config)
    monkeypatch.setattr("nvflow.core.console.warning", warnings.append)
    tasks = (_job("train.0", gpus=8), _job("prepare.0"), _job("score.0"))

    _warn_about_cluster_config(tasks, cluster="test")

    assert len(warnings) == 2
    assert "partition 'cpu'" in warnings[0] and "100-00:00:00" in warnings[0]
    assert "'timeout' is not used; did you mean 'timeouts'?" in warnings[1]


def test_tasks_without_readiness_files_leave_the_cluster_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(_cluster: str) -> dict[str, Any]:
        raise AssertionError("no readiness file to remove")

    monkeypatch.setattr("nvflow.cluster.load_target_config", unexpected)

    _clear_service_readiness((_service_task("after_start"), _task()), cluster="test")


def _submitted_commands(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nvflow.execution.engines.slurm._run_command",
        lambda parameters, **_kwargs: calls.append(parameters),
    )
    return calls


def test_a_substage_task_alone_in_its_job_submits_without_the_grouping_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _submitted_commands(monkeypatch)
    [group] = _job_groups((_job("embed.0", "vllm", gpus=1),))

    _submit_command(_grouped_task(group), cluster="test", dependency_names=(), excluded_jobs=set())

    [call] = calls
    assert SLURM_GROUP_JOBS not in call
    assert (call["container"], call["num_gpus"]) == ("vllm", 1)


def test_cleanup_declaration_is_not_forwarded_to_run_cmd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _submitted_commands(monkeypatch)
    task = TaskPlan(
        task_id="stage.main",
        stage="stage",
        name="stage",
        operation="command",
        commands=(
            CommandPlan(
                "echo ready",
                "nemo-skills",
                runtime_role="nemo-skills",
            ),
        ),
        parameters={
            "log_dir": "/logs",
            "slurm_cleanup_experiments": ("stage",),
        },
    )

    _submit_command(task, cluster="test", dependency_names=(), excluded_jobs=set())

    [call] = calls
    assert set(call) == {"command", "cluster", "expname", "run_after", "container", "log_dir"}


def test_commands_with_options_only_nemo_skills_implements_submit_through_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _submitted_commands(monkeypatch)
    delegated: list[dict[str, Any]] = []
    patched: list[bool] = []
    monkeypatch.setattr(
        "nvflow.integrations.nemo_skills.slurm.apply_sbatch_args_autopatch",
        lambda: patched.append(True),
    )
    monkeypatch.setattr(
        "nvflow.integrations.nemo_skills.commands.run_cmd",
        lambda *, ctx, **parameters: delegated.append(parameters) if patched else None,
    )

    def submit(**parameters: Any) -> None:
        task = _grouped_task([_job("serve.0", gpus=1)])
        task = replace(task, parameters={**task.parameters, **parameters})
        _submit_command(task, cluster="test", dependency_names=(), excluded_jobs=set())

    submit(with_sandbox=False, server_nodes=1, model=None)
    submit(model="/models/judge", server_gpus=8)

    assert len(native) == 1
    [call] = delegated
    assert (call["model"], call["server_gpus"]) == ("/models/judge", 8)
    with pytest.raises(ValueError, match="unknown run_cmd options: server_gpu"):
        submit(server_gpu=8)


@pytest.mark.requires_nemo
def test_service_cleanup_job_carries_the_job_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    from nvflow.execution.engines.slurm import _sbatch_host_cleanup
    from nvflow.integrations.nemo_skills.slurm import job_comment

    scripts: list[str] = []

    def run(_argv: list[str], *, input: str, **_kwargs: object) -> SimpleNamespace:
        scripts.append(input)
        return SimpleNamespace(returncode=0, stdout="Submitted batch job 2", stderr="")

    monkeypatch.setattr("nvflow.execution.engines.slurm.subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr("nvflow.cluster.launcher_is_remote", lambda _config: False)
    task = TaskPlan(
        task_id="training.cleanup.0",
        stage="training",
        name="train-judge-cleanup-0",
        operation="cleanup",
        parameters={"slurm_cleanup_target": "train-judge-0", "slurm": {"log_dir": "/logs"}},
    )
    comment = "nvflow,workflow=demo:train/small,stage=training"
    config = {"executor": "slurm", "account": "acct", "mounts": ["/lustre/logs:/logs"]}

    with job_comment(comment):
        _sbatch_host_cleanup(task, "1000", config)
    _sbatch_host_cleanup(task, "1001", config)

    assert f"#SBATCH --comment={comment}" in scripts[0].splitlines()
    assert "--comment" not in scripts[1]


@pytest.mark.requires_nemo
def test_service_cleanup_job_honours_the_clusters_extra_sbatch_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvflow.execution.engines.slurm import _sbatch_host_cleanup
    from nvflow.integrations.nemo_skills.slurm import job_comment

    scripts: list[str] = []

    def run(_argv: list[str], *, input: str, **_kwargs: object) -> SimpleNamespace:
        scripts.append(input)
        return SimpleNamespace(returncode=0, stdout="Submitted batch job 2", stderr="")

    monkeypatch.setattr("nvflow.execution.engines.slurm.subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr("nvflow.cluster.launcher_is_remote", lambda _config: False)
    task = TaskPlan(
        task_id="training.cleanup.0",
        stage="training",
        name="train-judge-cleanup-0",
        operation="cleanup",
        parameters={"slurm_cleanup_target": "train-judge-0", "slurm": {"log_dir": "/logs"}},
    )
    config = {
        "executor": "slurm",
        "account": "acct",
        "mounts": ["/lustre/logs:/logs"],
        "extra_sbatch_args": [
            "--qos=high",
            "--exclusive",
            "--mem=0",
            "--time=01:00:00",
            "--comment=cluster-label",
        ],
    }

    with job_comment("nvflow,stage=training"):
        _sbatch_host_cleanup(task, "1000", config)

    lines = scripts[0].splitlines()
    assert "#SBATCH --qos=high" in lines
    ignored = ("#SBATCH --exclusive", "#SBATCH --mem")
    assert not [line for line in lines if line.startswith(ignored)]
    assert [line for line in lines if line.startswith("#SBATCH --time")] == [
        "#SBATCH --time=00:05:00"
    ]
    assert [line for line in lines if line.startswith("#SBATCH --comment")] == [
        "#SBATCH --comment=cluster-label"
    ]
