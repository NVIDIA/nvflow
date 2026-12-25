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
"""How NVFlow lays a job of several steps out on NeMo-Run."""

from __future__ import annotations

import types
from collections.abc import Iterator
from typing import Any

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_run")

from nvflow.integrations.nemo_run.experiments import (  # noqa: E402
    SlurmGroup,
    SlurmStep,
    add_slurm_job,
    experiment_handles,
)

CLUSTER = {
    "executor": "slurm",
    "account": "acct",
    "partition": "batch",
    "mounts": ["/lustre/work:/workspace", "/lustre/hf:/hf"],
    "env_vars": ["HF_HOME=/hf"],
    "containers": {},
}


@pytest.fixture(autouse=True)
def _starter_project() -> Iterator[None]:
    from nvflow.project import ProjectResolver
    from nvflow.project.packaging import project_submission

    with project_submission(ProjectResolver().resolve_reference("starter")):
        yield


def _added(group: SlurmGroup, **options: Any) -> tuple[list[Any], list[Any]]:
    calls: list[Any] = []
    add_slurm_job(
        types.SimpleNamespace(add=lambda *args, **kwargs: calls.append((args, kwargs))),
        groups=[group],
        cluster_config=CLUSTER,
        log_dir="/workspace/logs",
        **options,
    )
    [((scripts,), added)] = calls
    return scripts, added["executor"]


def test_steps_spanning_the_group_come_first_so_they_size_the_allocation() -> None:
    group = SlurmGroup(
        name="judge",
        steps=(SlurmStep("client", "image"), SlurmStep("serve", "image", spans_group=True)),
        nodes=2,
        gpus_per_node=8,
    )

    scripts, executors = _added(group)

    assert [script.inline.rsplit("&& ", 1)[-1] for script in scripts] == ["serve", "client"]
    assert [executor.nodes for executor in executors] == [2, 1]


def test_only_the_first_step_waits_on_other_experiments() -> None:
    group = SlurmGroup(
        name="judge",
        steps=(SlurmStep("serve", "image", spans_group=True), SlurmStep("client", "image")),
        nodes=1,
        gpus_per_node=8,
    )

    _, executors = _added(group, after_jobs=["slurm:///1/master/0"])

    assert [executor.dependencies for executor in executors] == [["slurm:///1/master/0"], None]


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        (
            "nemo_skills",
            r"Experiment old-stage was submitted through NeMo-Skills; reading it needs "
            r"NeMo-Skills in the project's environment \(from the root of an NVFlow checkout: "
            r"uv run --project projects/<name> nvflow \.\.\.\)",
        ),
        ("other_package", "No module named 'other_package'"),
    ],
)
def test_reading_an_experiment_nemo_skills_submitted_says_where_to_get_it(
    monkeypatch: pytest.MonkeyPatch, missing: str, message: str
) -> None:
    import nemo_run as run

    def saved_naming_a_missing_class(_title: str) -> Any:
        # As Fiddle reports a class it cannot import while loading an experiment.
        try:
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(f"{error}\nFiddle context: importing a pyref") from None

    monkeypatch.setattr(run.Experiment, "from_title", saved_naming_a_missing_class)
    experiment_handles.cache_clear()
    try:
        with pytest.raises(ModuleNotFoundError, match=message):
            experiment_handles("old-stage")
    finally:
        experiment_handles.cache_clear()


@pytest.mark.parametrize(
    ("switch", "stops"),
    [
        ("NVFLOW_DISABLE_MOUNT_CHECK", False),
        ("NEMO_SKILLS_DISABLE_MOUNT_CHECK", False),
        (None, True),
    ],
)
def test_a_mount_check_switch_reports_missing_sources_without_stopping(
    monkeypatch: pytest.MonkeyPatch, switch: str | None, stops: bool
) -> None:
    from nvflow.integrations.nemo_run import executors
    from nvflow.integrations.nemo_run import experiments as module

    checks: list[bool] = []
    monkeypatch.setattr(executors, "patch_heterogeneous_dependencies", lambda: None)
    monkeypatch.setattr(
        module,
        "check_remote_mount_directories",
        lambda _sources, _config, exit_on_failure: checks.append(exit_on_failure),
    )
    monkeypatch.setattr(module, "target_tunnel", lambda _config: object())
    monkeypatch.setattr(module, "cluster_key", lambda _tunnel: "cluster")
    monkeypatch.setattr(module, "CODE_REUSE", {})
    for name in ("NVFLOW_DISABLE_MOUNT_CHECK", "NEMO_SKILLS_DISABLE_MOUNT_CHECK"):
        monkeypatch.delenv(name, raising=False)
    if switch is not None:
        monkeypatch.setenv(switch, "true")

    module.run_slurm_experiment(types.SimpleNamespace(run=lambda **_kwargs: None), CLUSTER)

    assert checks == [stops]


def test_environment_errors_name_variables_but_never_print_their_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvflow.integrations.nemo_run.executors import job_environment
    from nvflow.integrations.nemo_run.experiments import check_hf_home

    for key in ("required_env_vars", "env_vars"):
        with pytest.raises(ValueError, match="for TOKEN") as malformed:
            job_environment({key: ["TOKEN=secret=="]})
        assert "secret" not in str(malformed.value)

    monkeypatch.delenv("TOKEN", raising=False)
    with pytest.raises(ValueError, match="TOKEN") as unresolved:
        job_environment({"env_vars": ["TOKEN=se$cret"]})
    assert "cret" not in str(unresolved.value)

    with pytest.raises(RuntimeError, match=r"\['TOKEN'\]") as missing:
        check_hf_home({**CLUSTER, "env_vars": ["TOKEN=secret"]})
    assert "secret" not in str(missing.value)
