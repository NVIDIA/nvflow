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
"""Semantic plan tests for the native Gym rollout control plane."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

pytestmark = pytest.mark.requires_nemo
pytest.importorskip("nemo_skills")

import nvflow.integrations.nemo_gym.native_rollout as native_rollout  # noqa: E402
from nvflow.integrations.nemo_gym.generation import build_rollout_config  # noqa: E402
from nvflow.integrations.nemo_gym.job_scripts import (  # noqa: E402
    ServerAddress,
    _read_server_addresses,
    _wrap_server_with_dynamic_port,
)
from nvflow.integrations.nemo_gym.native_contract import (  # noqa: E402
    NativeGymOutputLayout,
    run_manifest_path_for,
)
from nvflow.integrations.nemo_gym.native_rollout import (  # noqa: E402
    NativeRolloutConfigError,
    build_rollout_jobs,
    parse_rollout_config,
)
from nvflow.integrations.nemo_gym.native_sharding import prepare_input_shard  # noqa: E402
from nvflow.integrations.nemo_gym.vllm_judge import build_vllm_server_args  # noqa: E402


def _config(**rollout_overrides: Any) -> dict[str, Any]:
    rollout = {
        "input_data": "/data/finance.jsonl",
        "num_repeats": 3,
        "num_chunks": 2,
        "dependent_jobs": 1,
        "max_num_samples": 12,
        "num_samples_in_parallel": 32,
        "responses_create_params": {
            "temperature": 0.7,
            "metadata": {"purpose": "difficulty"},
        },
        "models": {
            "policy": {
                "deployment": "external",
                "model": "/models/policy",
                "base_url": "https://policy.example/v1",
            },
        },
    }
    rollout.update(rollout_overrides)
    return {
        "output_dir": "/outputs/collect/finance",
        "container": "nemo-gym",
        "dataset_selection_container": "nemo-gym",
        "vllm_container": "vllm",
        "environments": {
            "finance": {
                "config_paths": ["env.yaml", "sandbox.yaml"],
                "agent_name": "finance_agent",
            }
        },
        "rollout": rollout,
    }


_POLICY_DEPLOYMENTS = [
    {
        "deployment": "gym",
        "model": "/models/policy",
        "num_gpus": 2,
        "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
    },
    {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
    },
    {
        "deployment": "external",
        "model": "policy",
        "base_url": "https://policy.example/v1",
    },
]


def test_sdg_outer_chunks_are_independent_of_gym_repeats() -> None:
    config = build_rollout_config(
        input_file="/data/input.jsonl",
        output_dir="/data/output",
        gym_config_paths=["environment.yaml"],
        gym_agent_name="agent",
        container="nemo-gym",
        vllm_container="vllm",
        installation_command=None,
        model_path="/models/policy",
        num_gpus=4,
        num_chunks=2,
        num_repeats=5,
    )

    assert config["rollout"]["num_chunks"] == 2
    assert config["rollout"]["num_repeats"] == 5


def _generation_config(**overrides: Any) -> dict[str, Any]:
    return build_rollout_config(
        input_file="/data/input.jsonl",
        output_dir="/data/output",
        gym_config_paths=["environment.yaml"],
        gym_agent_name="agent",
        container="nemo-gym",
        vllm_container="vllm",
        installation_command=None,
        **overrides,
    )


def test_sdg_generation_still_builds_its_policy_from_model_settings() -> None:
    config = _generation_config(
        model_path="/models/policy",
        num_gpus=4,
        vllm_extra={"max_model_len": 4096, "num_samples_in_parallel": 8},
    )

    assert config["rollout"]["models"]["policy"] == {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
        "server_nodes": 1,
        "gym_model": {"vllm_serve_kwargs": {"max_model_len": 4096}},
    }
    assert config["rollout"]["num_samples_in_parallel"] == 8


def test_a_rollout_block_replaces_the_model_settings() -> None:
    policy = {
        "model": "/models/policy",
        "container": "vllm",
        "num_gpus": 4,
        "deployment": "nvflow",
        "gym_model": {
            "uses_reasoning_parser": True,
            "chat_template_kwargs": {"enable_thinking": True},
            "vllm_serve_kwargs": {"max_model_len": 131072},
        },
    }

    rollout = {
        "models": {"policy": policy},
        "num_chunks": 3,
        "num_samples_in_parallel": 16,
        "responses_create_params": {"max_output_tokens": 1024},
    }

    config = _generation_config(rollout=rollout)

    assert config["rollout"] == {
        **rollout,
        "num_repeats": 1,
        "input_data": "/data/input.jsonl",
    }
    assert config["rollout"]["models"]["policy"] is not policy
    assert parse_rollout_config(config).policy.gym_model["chat_template_kwargs"] == {
        "enable_thinking": True
    }
    with pytest.raises(ValueError, match="rollout.models.policy.model"):
        parse_rollout_config(_generation_config(model_path=None, num_gpus=4))
    for setting, value in (
        ("vllm_extra", {"max_model_len": 4096}),
        ("model_path", "/models/other"),
        ("inference_params", {"temperature": 0.0}),
    ):
        with pytest.raises(ValueError, match=f"leave out {setting}"):
            _generation_config(rollout=rollout, **{setting: value})


def _groups(job: dict[str, Any]) -> list[Any]:
    return list(job.get("groups") or [job["group"]])


def _rendered_commands(job: dict[str, Any]) -> list[str]:
    rendered = []
    for group in _groups(job):
        for command in group.commands:
            inline = command.script.inline
            rendered.append(inline() if callable(inline) else str(inline))
    return rendered


@pytest.mark.parametrize("dependent_jobs", [0, 3])
def test_dependent_jobs_leaves_the_retry_cap_to_gym(dependent_jobs: int) -> None:
    params = parse_rollout_config(_config(dependent_jobs=dependent_jobs))
    first = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert "NEMO_GYM_MAX_ROLLOUT_ATTEMPTS" not in first


def test_without_chained_attempts_a_one_group_chunks_analysis_waits_for_success() -> None:
    jobs = build_rollout_jobs(parse_rollout_config(_config(dependent_jobs=0)), {}, "native")
    collect = jobs[0]
    [analysis] = [job for job in jobs if job["role"] == "analyze-rollouts"]

    assert len(_groups(collect)) == 1
    assert _groups(analysis)[0].hardware.sbatch_kwargs is None


def test_a_chunk_of_more_than_one_group_is_analyzed_after_any_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        native_rollout,
        "make_server_script",
        lambda config, cluster, *, role, **kwargs: _FakeServer(role),
    )
    policy = {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
        "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
    }
    judge = {
        "deployment": "nvflow",
        "model": "/models/judge",
        "num_gpus": 4,
        "gym_model": {
            "return_token_id_information": False,
            "vllm_serve_kwargs": {"tensor_parallel_size": 4},
        },
    }
    params = parse_rollout_config(
        _config(models={"policy": policy, "judge": judge}, dependent_jobs=0)
    )
    jobs = build_rollout_jobs(params, {}, "profile")
    collect = jobs[0]
    [analysis] = [job for job in jobs if job["role"] == "analyze-rollouts"]

    assert len(_groups(collect)) == 2
    assert _groups(analysis)[0].hardware.sbatch_kwargs == {"dependency_type": "afterany"}


def test_topology_keeps_repeats_inside_each_chunk_and_chains_attempts() -> None:
    params = parse_rollout_config(_config())
    jobs = build_rollout_jobs(params, {}, "native", ["prepare-exp"])

    assert [job["name"] for job in jobs] == [
        "native-job-0-collect-rollouts-chunk-0-attempt-0",
        "native-job-0-collect-rollouts-chunk-0-attempt-1",
        "native-job-0-collect-rollouts-chunk-1-attempt-0",
        "native-job-0-collect-rollouts-chunk-1-attempt-1",
        "native-job-1-analyze-rollouts",
    ]
    assert jobs[0]["dependencies"] == ["prepare-exp"]
    assert jobs[1]["dependencies"] == [jobs[0]]
    assert jobs[2]["dependencies"] == ["prepare-exp"]
    assert jobs[3]["dependencies"] == [jobs[2]]
    assert jobs[4]["dependencies"] == [jobs[1], jobs[3]]
    assert all(
        (group.hardware.sbatch_kwargs or {}).get("dependency_type") != "afterany"
        for group in _groups(jobs[0])
    )
    assert all(
        group.hardware.sbatch_kwargs["dependency_type"] == "afterany" for group in _groups(jobs[1])
    )
    assert _groups(jobs[4])[0].hardware.sbatch_kwargs == {"dependency_type": "afterany"}

    first = "\n".join(_rendered_commands(jobs[0]))
    assert "gym eval run" in first
    assert "--num-repeats 3" in first
    assert "--resume" in first
    assert "+num_repeats_add_seed=true" in first
    assert "+route_failures_to_sidecar=true" in first
    assert "NVFLOW_ROLLOUT_HEAD_PORT=$(find_free_port)" in first
    assert '+head_server.host="127.0.0.1"' in first
    assert "+head_server.port=${NVFLOW_ROLLOUT_HEAD_PORT}" in first
    assert "head_server.port=11000" not in first
    assert first.index("NVFLOW_ROLLOUT_HEAD_PORT=$(find_free_port)") < first.index("gym eval run")
    assert "--chunk-index 0" in first
    assert "--num-chunks 2" in first
    assert "--max-num-samples 12" in first
    assert "--behavior-sha256" in first
    assert "output-rs" not in first
    assert ".complete" not in first


def test_collection_uses_a_generated_dataset_config_for_e2e_serving() -> None:
    params = parse_rollout_config(_config())
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert (
        "/outputs/collect/finance/jobs/job-0-collect-rollouts/chunks/chunk-0/"
        "outputs/rollouts/preprocessed_datasets/train.jsonl" in command
    )
    assert (
        "--config /outputs/collect/finance/jobs/job-0-collect-rollouts/"
        "chunks/chunk-0/outputs/dataset_config.yaml"
    ) in command
    gym_run = command[command.index("gym eval run") :]
    assert "--input" not in gym_run
    assert "--agent finance_agent" in gym_run
    assert "--split train" in gym_run
    assert "+reuse_existing_data_preparation=true" in gym_run
    assert "datasets=[{" not in gym_run
    assert "--disable-aggregation" in gym_run
    assert "--no-health-check" in gym_run
    assert command.count("--shard-manifest") == 3


def test_minimal_provider_config_defers_topology_to_gym_runtime() -> None:
    config = _config()
    config["environments"] = {
        "dataset-target": {
            "config_paths": [
                "resources_servers/finance_sec_search/configs/finance_sec_search.yaml"
            ],
            "agent_name": "finance_agent",
        }
    }

    params = parse_rollout_config(config)
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert params.agent_name == "finance_agent"
    assert "nvflow.integrations.nemo_gym.runtime_binding" in command
    assert "--agent finance_agent" in command
    assert "dataset-target.resources_servers" not in command
    syntax = subprocess.run(["bash", "-n"], input=command, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr


def test_policy_as_judge_route_is_generated_from_gym_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def capture_binding(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "true"

    monkeypatch.setattr(
        native_rollout,
        "render_runtime_binding_command",
        capture_binding,
    )

    config = _config()
    route = {"judge_model_server": {"name": "policy_model"}}
    config["environments"]["finance"]["gym"] = {
        "finance_resources": {"resources_servers": {"finance": {**route, "api_key": "private"}}},
        "model_endpoint_readiness_timeout_seconds": 10,
    }
    native_rollout._write_dataset_config(parse_rollout_config(config), 0)

    assert captured["judge_model_name"] == "policy_model"
    # The provider YAML can name a separate judge. Gym validates that reference
    # before the generated dataset overlay can redirect it to the policy.
    assert captured["config_overrides"] == {
        "finance_resources": {"resources_servers": {"finance": route}}
    }


def test_collection_refuses_orphan_rollouts_without_identity_manifest() -> None:
    params = parse_rollout_config(_config())
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert "rollout artifacts exist without identity manifest" in command
    assert "/chunks/chunk-0/manifest.json" in command
    assert "/chunks/chunk-0/outputs/rollouts.jsonl" in command


def test_collection_rejects_legacy_flat_output_tree() -> None:
    params = parse_rollout_config(_config())
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert "legacy flat Gym artifacts exist" in command
    assert f"{params.output_dir}/rollouts.jsonl" in command
    assert f"{params.output_dir}/train.jsonl.done" in command


def test_analyze_job_validates_every_shard_and_uses_native_analysis_commands() -> None:
    config = _config()
    config["installation_command"] = "echo INSTALL_GYM"
    params = parse_rollout_config(
        config,
        report_module="finance.report",
    )
    analyze_job = build_rollout_jobs(params, {}, "native")[-1]
    group = _groups(analyze_job)[0]
    analyze = group.commands[0].script.cmd

    assert analyze.count("native_sharding prepare") == 2
    assert analyze.count("native_sharding validate") == 3  # two shards + root guard
    assert analyze.count("--shard-manifest") == 6
    assert _groups(analyze_job)[0].hardware.num_gpus == 0
    assert "gym env start" in analyze
    assert "model_endpoint_readiness_timeout_seconds=0" in analyze
    chunks = "/outputs/collect/finance/jobs/job-0-collect-rollouts/chunks"
    root = "/outputs/collect/finance/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl"
    join = f'cat {chunks}/chunk-0/outputs/rollouts.jsonl {chunks}/chunk-1/outputs/rollouts.jsonl > "$_tmp"'
    [aggregate] = [line for line in analyze.splitlines() if "gym eval aggregate" in line]
    [environment] = [line for line in analyze.splitlines() if "gym env start" in line]
    assert analyze.index(join) < analyze.index("gym eval aggregate")
    assert f"--input-glob {root} --output {root}" in aggregate
    assert "+merge_shards=false" in aggregate
    assert "merge_shards" not in environment
    assert "gym eval profile" in analyze
    assert "gym eval health-check" in analyze
    metrics = "python3 -m nvflow.integrations.nemo_gym.workers.nvflow_metrics"
    [metrics_line] = [line for line in analyze.splitlines() if metrics in line]
    assert f"--gym-metrics {root.removesuffix('.jsonl')}_aggregate_metrics.json" in metrics_line
    assert f"--rollouts {root}" in metrics_line
    assert (
        "--output /outputs/collect/finance/jobs/job-1-analyze-rollouts/analysis/nvflow_metrics.json"
        in (metrics_line)
    )
    assert analyze.index("gym eval health-check") < analyze.index(metrics)
    assert analyze.index(metrics) < analyze.index("python3 -m finance.report")
    assert "--artifact nvflow_metrics=" in analyze
    assert "python3 -m finance.report" in analyze
    assert "/jobs/job-1-analyze-rollouts/analysis/evaluation" in analyze
    assert "/jobs/job-1-analyze-rollouts/completion.json" in analyze
    assert "rebuilding invalid root rollout completion evidence" in analyze
    root_guard = analyze.split("else", 1)[0]
    assert "--behavior-sha256" in root_guard
    assert group.log_dir.endswith("/jobs/job-1-analyze-rollouts/logs")
    assert group.commands[0].script.installation_command == "echo INSTALL_GYM"
    assert analyze.index("gym eval profile") < analyze.index("finance.report")
    syntax = subprocess.run(["bash", "-n"], input=analyze, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr


def test_a_gym_readiness_wait_reaches_the_rollouts_but_never_the_aggregation() -> None:
    config = _config()
    config["environments"]["finance"]["gym"] = {"model_endpoint_readiness_timeout_seconds": 3600}
    jobs = build_rollout_jobs(parse_rollout_config(config), {}, "native")

    collect = "\n".join(_rendered_commands(jobs[0]))
    analyze = _groups(jobs[-1])[0].commands[0].script.cmd

    assert "model_endpoint_readiness_timeout_seconds=3600" in collect
    assert "model_endpoint_readiness_timeout_seconds=0" in analyze
    assert "model_endpoint_readiness_timeout_seconds=3600" not in analyze


@pytest.mark.parametrize("policy", _POLICY_DEPLOYMENTS)
def test_live_plan_keeps_guarded_attempts_for_completed_chunks(
    policy: dict[str, Any],
) -> None:
    class _CompletedFilesystem:
        def batch_exists(self, paths: list[str]) -> dict[str, bool]:
            return dict.fromkeys(paths, True)

    config = _config(models={"policy": deepcopy(policy)})
    planned = native_rollout.rollout(
        config,
        "test",
        "execute-resume",
        inspect_live_state=True,
        filesystem=cast(Any, _CompletedFilesystem()),
    )

    assert len([job for job in planned if "-attempt-" in job["name"]]) == 4
    attempt = "\n".join(_rendered_commands(planned[0]))
    assert "completion.json" in attempt
    assert "native_sharding validate" in attempt
    assert "removing invalid completion marker" in attempt


@pytest.mark.parametrize("server_nodes", [1, 2, 4, 8])
def test_live_plan_matches_static_plan_without_building_executors(
    monkeypatch: pytest.MonkeyPatch,
    server_nodes: int,
) -> None:
    import nemo_skills
    import nemo_skills.pipeline.utils.declarative as declarative
    import nemo_skills.pipeline.utils.exp as exp

    from nvflow.integrations.nemo_skills import stage_plan_from_jobs

    def no_executor(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("planning built a scheduler executor")

    monkeypatch.setattr(exp, "get_executor", no_executor)
    monkeypatch.setattr(declarative, "get_executor", no_executor)

    class _MissingFilesystem:
        def batch_exists(self, paths: list[str]) -> dict[str, bool]:
            return dict.fromkeys(paths, False)

    policy = {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 8,
        "server_nodes": server_nodes,
    }

    def plan(*, live: bool) -> tuple[Any, ...]:
        jobs = native_rollout.rollout(
            _config(models={"policy": policy}),
            "test",
            "multi-node",
            inspect_live_state=live,
            filesystem=cast(Any, _MissingFilesystem()) if live else None,
        )
        return stage_plan_from_jobs("collect_rollouts", jobs, output_dir="/outputs/collect").tasks

    live = plan(live=True)

    assert live == plan(live=False)
    assert server_nodes in {resource.nodes for task in live for resource in task.resources}
    commands = "\n".join(command.command for task in live for command in task.commands)
    assert "/nemo_run/code" in commands
    assert str(Path(nemo_skills.__file__).parents[1]) not in commands


def test_live_resume_prunes_only_content_validated_chunks() -> None:
    params = parse_rollout_config(_config())

    class _ValidatedFilesystem:
        def batch_completion_matches(self, probes):
            assert len(probes) == 2
            assert all(probe["behavior_sha256"] for probe in probes)
            assert all(probe["source"] == params.input_data for probe in probes)
            assert [probe["shard_manifest"] for probe in probes] == [
                params.layout.chunk_manifest(index).as_posix() for index in range(2)
            ]
            assert all(
                probe["manifest_behavior_sha256"] == native_rollout._rollout_config_sha256(params)
                for probe in probes
            )
            return [True, False]

    completed = native_rollout._completed_chunks(
        params,
        cast(Any, _ValidatedFilesystem()),
    )
    jobs = build_rollout_jobs(
        params,
        {},
        "resume",
        ["prepare-exp"],
        completed_chunks=completed,
    )

    assert completed == frozenset({0})
    assert [job["name"] for job in jobs] == [
        "resume-job-0-collect-rollouts-chunk-1-attempt-0",
        "resume-job-0-collect-rollouts-chunk-1-attempt-1",
        "resume-job-1-analyze-rollouts",
    ]


def test_resume_checks_source_identity_before_skipping_installation() -> None:
    config = _config()
    config["installation_command"] = "echo INSTALL_GYM"
    params = parse_rollout_config(config)
    script = native_rollout._collection_script(
        params,
        0,
        params.policy.base_url,
        None,
        port_preamble="",
    )

    completion_guard = (
        "if [ -f /outputs/collect/finance/jobs/job-0-collect-rollouts/"
        "chunks/chunk-0/completion.json"
    )
    assert script.index("native_sharding prepare") < script.index(completion_guard)
    assert script.index(completion_guard) < script.index("INSTALL_GYM")
    assert (
        "--shard-manifest /outputs/collect/finance/jobs/"
        "job-0-collect-rollouts/chunks/chunk-0/manifest.json"
    ) in script
    assert "chunks/chunk-0/outputs/manifest.json" not in script


def test_empty_chunk_guard_completes_before_installing_or_running_gym() -> None:
    config = _config(num_chunks=4)
    config["installation_command"] = "echo INSTALL_GYM"
    params = parse_rollout_config(config)
    script = native_rollout._collection_script(
        params,
        2,
        params.policy.base_url,
        None,
        port_preamble="",
    )

    assert "selected_row_count" in script
    assert script.index("selected_row_count") < script.index("INSTALL_GYM")
    assert script.index("selected_row_count") < script.index("gym eval run")
    assert "--shard-manifest" in script


def test_allowed_empty_input_publishes_empty_analysis_instead_of_running_gym() -> None:
    allowed = parse_rollout_config(_config(num_repeats=1, allow_empty_input=True))
    default = parse_rollout_config(_config(num_repeats=1))
    jobs = build_rollout_jobs(allowed, {}, "native")
    collect, analyze = ("\n".join(_rendered_commands(job)) for job in (jobs[0], jobs[-1]))

    assert "--allow-empty" in collect and "--allow-empty" in analyze
    assert (
        analyze.index("gym eval health-check")
        < analyze.index("No input rows")
        < (
            analyze.index(
                "native_sharding complete --materialized-inputs /outputs/collect/finance/jobs/job-1"
            )
        )
    )
    default_analyze = "\n".join(_rendered_commands(build_rollout_jobs(default, {}, "native")[-1]))
    assert "--allow-empty" not in default_analyze and "No input rows" not in default_analyze
    explicit_off = parse_rollout_config(_config(num_repeats=1, allow_empty_input=False))
    sha = native_rollout._rollout_config_sha256
    assert sha(default) == sha(explicit_off) != sha(allowed)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"rollout": {"allow_empty_input": "yes"}}, "true or false"),
        ({"blade": {"enabled": True, "command": "blade-tool analyze"}}, "cannot be combined"),
    ],
)
def test_allow_empty_input_fails_closed(extra: dict[str, Any], message: str) -> None:
    config = _config(allow_empty_input=True)
    config["rollout"].update(extra.pop("rollout", {}))
    config.update(extra)

    with pytest.raises(NativeRolloutConfigError, match=message):
        parse_rollout_config(config)


def test_single_repeat_skips_unsupported_profile_command() -> None:
    params = parse_rollout_config(_config(num_repeats=1))
    postprocess = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[-1]))

    assert "gym eval profile" not in postprocess
    assert "gym eval health-check" in postprocess


def test_single_chunk_aggregates_before_gym_shuts_down() -> None:
    params = parse_rollout_config(_config(num_chunks=1))
    jobs = build_rollout_jobs(params, {}, "single")
    attempt = "\n".join(_rendered_commands(jobs[0]))
    postprocess = "\n".join(_rendered_commands(jobs[-1]))

    assert "--disable-aggregation" not in attempt
    assert "rollouts_aggregate_metrics.json" in postprocess
    assert "if [ -s " in postprocess
    assert "gym env start" in postprocess  # fallback for older/incomplete shards only


def test_dataset_selection_requires_multiple_repeats() -> None:
    config = _config(num_repeats=1)
    config["dataset_selection"] = {
        "mode": "scalar_variance",
        "unprofiled_samples": "exclude",
    }

    with pytest.raises(NativeRolloutConfigError, match="num_repeats.*>= 2"):
        parse_rollout_config(config)


def test_optional_blade_runs_inside_analyze_before_dataset_publication() -> None:
    config = _config()
    config["blade"] = {"enabled": True, "command": "blade-tool analyze"}
    config["dataset_selection"] = {
        "mode": "scalar_variance",
        "unprofiled_samples": "exclude",
    }
    params = parse_rollout_config(config)

    jobs = build_rollout_jobs(params, {}, "native")

    assert [job["name"] for job in jobs[-2:]] == [
        "native-job-1-analyze-rollouts",
        "native-job-2-build-training-dataset",
    ]
    assert jobs[-1]["dependencies"] == [jobs[-2]]
    analyze = "\n".join(_rendered_commands(jobs[-2]))
    assert "NVFLOW_REWARD_PROFILE=" in analyze
    assert "NVFLOW_BLADE_OUTPUT_DIR=" in analyze
    assert analyze.index("gym eval profile") < analyze.index("blade-tool analyze")
    assert analyze.index("blade-tool analyze") < analyze.index("native_sharding complete")
    assert _groups(jobs[-2])[0].log_dir.endswith("/jobs/job-1-analyze-rollouts/logs")
    selection_command = "\n".join(_rendered_commands(jobs[-1]))
    assert "nvflow.integrations.nemo_gym.workers.build_training_dataset" in selection_command
    assert _groups(jobs[-1])[0].log_dir.endswith("/jobs/job-2-build-training-dataset/logs")


def test_shared_dataset_selection_uses_native_profile_without_difficulty_file() -> None:
    config = _config()
    config["dataset_selection"] = {
        "mode": "scalar_variance",
        "min_std": 1e-6,
        "unprofiled_samples": "exclude",
        "success_threshold": 1.0,
    }
    params = parse_rollout_config(config)

    jobs = build_rollout_jobs(params, {}, "native")
    command = "\n".join(_rendered_commands(jobs[-1]))

    assert jobs[-1]["name"] == "native-job-2-build-training-dataset"
    assert "workers.build_training_dataset" in command
    assert "--materialized-inputs" in command
    assert "--responses-create-params-overrides" in command
    assert '"temperature":0.7' in command
    assert params.input_data in command
    assert params.output_dir in command
    assert "difficulty.jsonl" not in command


def test_disabling_dataset_selection_removes_stale_selected_data() -> None:
    params = parse_rollout_config(_config())
    postprocess = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[-1]))

    assert "rm -f" in postprocess
    assert f"{params.output_dir}/profiled.jsonl" in postprocess
    assert f"{params.output_dir}/train.jsonl" in postprocess
    assert "job-2-build-training-dataset/completion.json" in postprocess
    assert "selection_report.json" in postprocess


@pytest.mark.parametrize(
    ("model", "expected_gpus", "expected_fragment"),
    [
        (
            {
                "deployment": "gym",
                "model": "/models/native",
                "num_gpus": 4,
                "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
            },
            4,
            "local_vllm_model.vllm_serve_kwargs.tensor_parallel_size=4",
        ),
        (
            {
                "deployment": "external",
                "model_type": "openai_model",
                "model": "gpt-5",
                "base_url": "https://api.example/v1",
                "api_key_env": "HOSTED_API_KEY",
            },
            0,
            "${HOSTED_API_KEY}",
        ),
    ],
)
def test_gym_and_external_policy_deployments_route_resources_and_endpoints(
    model: dict[str, Any],
    expected_gpus: int,
    expected_fragment: str,
) -> None:
    params = parse_rollout_config(_config(models={"policy": model}))
    job = build_rollout_jobs(params, {}, "native")[0]

    assert sum(group.hardware.num_gpus or 0 for group in _groups(job)) == expected_gpus
    assert expected_fragment in "\n".join(_rendered_commands(job))


def test_gym_deployed_endpoint_gpu_topology_is_explicit_and_consistent() -> None:
    defaulted = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "gym",
                    "model": "/models/policy",
                    "num_gpus": 4,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
                },
            }
        )
    )
    assert defaulted.policy.gym_model["vllm_serve_kwargs"]["tensor_parallel_size"] == 4

    with pytest.raises(NativeRolloutConfigError, match="topology reserves 2 GPUs"):
        parse_rollout_config(
            _config(
                models={
                    "policy": {
                        "deployment": "gym",
                        "model": "/models/policy",
                        "num_gpus": 4,
                        "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
                    },
                }
            )
        )

    with pytest.raises(NativeRolloutConfigError, match="uses_reasoning_parser=true"):
        parse_rollout_config(
            _config(
                models={
                    "policy": {
                        "deployment": "gym",
                        "model": "/models/policy",
                        "num_gpus": 2,
                        "gym_model": {
                            "vllm_serve_kwargs": {
                                "tensor_parallel_size": 2,
                                "reasoning_parser": "qwen3",
                            }
                        },
                    },
                }
            )
        )


def test_gym_deployed_policy_and_judge_share_one_four_gpu_allocation() -> None:
    params = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "gym",
                    "model": "/models/qwen3-4b",
                    "num_gpus": 2,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
                },
                "judge": {
                    "deployment": "gym",
                    "model": "/models/gpt-oss-120b",
                    "num_gpus": 2,
                    "gym_model": {
                        "return_token_id_information": False,
                        "uses_reasoning_parser": False,
                        "vllm_serve_env_vars": {"VLLM_RAY_DP_PACK_STRATEGY": "strict"},
                        "vllm_serve_kwargs": {
                            "data_parallel_size": 1,
                            "tensor_parallel_size": 2,
                            "pipeline_parallel_size": 1,
                        },
                    },
                },
            }
        )
    )
    first = build_rollout_jobs(params, {}, "quickstart")[0]
    command = "\n".join(_rendered_commands(first))

    assert [group.hardware.num_gpus for group in _groups(first)] == [4]
    assert "policy_model.responses_api_models.local_vllm_model" in command
    assert "judge_model.responses_api_models.local_vllm_model" in command
    assert (
        "judge_model.responses_api_models.local_vllm_model.return_token_id_information=false"
        in command
    )
    assert (
        "judge_model.responses_api_models.local_vllm_model."
        'vllm_serve_env_vars.VLLM_RAY_DP_PACK_STRATEGY="strict"' in command
    )
    assert (
        "judge_model.responses_api_models.local_vllm_model."
        "vllm_serve_kwargs.pipeline_parallel_size=1" in command
    )
    assert "nvflow.integrations.nemo_gym.runtime_binding" in command
    assert "finance_resources.resources_servers.finance.judge_model_server.name" not in command


def test_gym_deployed_judge_requires_ray_pack_strategy() -> None:
    judge = {
        "deployment": "gym",
        "model": "/models/judge",
        "num_gpus": 2,
        "gym_model": {
            "return_token_id_information": False,
            "uses_reasoning_parser": False,
            "vllm_serve_env_vars": {},
            "vllm_serve_kwargs": {
                "data_parallel_size": 1,
                "tensor_parallel_size": 2,
                "pipeline_parallel_size": 1,
            },
        },
    }

    with pytest.raises(NativeRolloutConfigError, match="VLLM_RAY_DP_PACK_STRATEGY"):
        parse_rollout_config(
            _config(
                models={
                    "policy": _POLICY_DEPLOYMENTS[0],
                    "judge": judge,
                }
            )
        )


def test_policy_as_judge_uses_gym_resource_server_reference() -> None:
    config = _config()
    config["environments"]["finance"]["gym"] = {
        "finance_resources": {
            "resources_servers": {"finance": {"judge_model_server": {"name": "policy_model"}}}
        }
    }
    params = parse_rollout_config(config)
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "reuse-policy")[0]))

    assert params.judge is None
    assert (
        'finance_resources.resources_servers.finance.judge_model_server.name="policy_model"'
        in command
    )
    assert "judge_model.responses_api_models" not in command


@pytest.mark.parametrize(
    ("rows", "configs", "expected"),
    [
        ((0, 2), (1,), 1),  # one source task and two repeats, both in the second chunk
        ((0, 2), (0, 1), 1),  # stale config in an empty chunk
        ((2, 2), (0, 1), 0),
        ((2, 2), (1,), 1),
        ((0, 2), (0,), None),
    ],
)
def test_aggregation_uses_a_config_from_a_populated_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: tuple[int, int],
    configs: tuple[int, ...],
    expected: int | None,
) -> None:
    config = _config(num_chunks=2, allow_empty_input=True)
    config["output_dir"] = str(tmp_path / "output with spaces")
    params = parse_rollout_config(config)
    shards = [params.layout.chunk_artifacts(i) for i in range(2)]
    root = params.layout.analyzed_artifacts
    Path(root.rollouts.parent).mkdir(parents=True)
    for i, shard in enumerate(shards):
        output = Path(shard.rollouts)
        output.parent.mkdir(parents=True)
        output.write_text('{"reward":1}\n' * rows[i])
        if i in configs:
            output.with_name("dataset_config.yaml").write_text("agent: {}\n")

    # Run both generated Gym commands synchronously, without a live head server.
    monkeypatch.setattr(
        native_rollout,
        "_start_aggregate_environment",
        lambda command, log: f"NVFLOW_AGGREGATE_HEAD_PORT=1234\n{command}",
    )
    script = r"""set -euo pipefail
cleanup_aggregate_env() { :; }
gym() {
  while [ "$#" -gt 0 ]; do
    if [ "$1" = --config ] && [[ "$2" = */dataset_config.yaml ]]; then
      printf '%s\n' "$2"
      test -s "$2"
      return
    fi
    shift
  done
  return 1
}
""" + native_rollout._aggregate_shards(params, shards, root)
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)
    if expected is None:
        assert result.returncode != 0
        assert "dataset_config.yaml" in result.stderr
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        selected = shards[expected].rollouts.parent / "dataset_config.yaml"
        assert result.stdout.splitlines() == [str(selected)] * 2
        assert len(Path(root.rollouts).read_text().splitlines()) == sum(rows)


def test_analyze_job_aggregates_with_cpu_only_gym_environment() -> None:
    params = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "gym",
                    "model": "/models/policy",
                    "num_gpus": 2,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
                },
                "judge": {
                    "deployment": "external",
                    "model": "judge-v2",
                    "model_type": "openai_model",
                    "base_url": "https://judge.example/v1",
                },
            }
        )
    )
    jobs = build_rollout_jobs(params, {}, "aggregate")
    analyze = next(job for job in jobs if job["name"] == "aggregate-job-1-analyze-rollouts")
    command = "\n".join(_rendered_commands(analyze))

    assert "gym env start" in command
    assert "gym eval aggregate" in command
    assert "responses_api_models/vllm_model/configs/vllm_model.yaml" in command
    assert "responses_api_models/local_vllm_model/configs/local_vllm_model.yaml" not in command
    assert "+model_endpoint_readiness_timeout_seconds=0" in command
    assert '+head_server.host="127.0.0.1"' in command
    assert "+head_server.port=${NVFLOW_AGGREGATE_HEAD_PORT}" in command
    assert 'judge_model.responses_api_models.vllm_model.model="judge-v2"' in command
    assert command.index("gym env start") < command.index("gym eval aggregate")


def test_gym_policy_and_external_judge_use_one_role_contract() -> None:
    params = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "gym",
                    "model": "/models/policy",
                    "num_gpus": 4,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
                },
                "judge": {
                    "deployment": "external",
                    "model_type": "openai_model",
                    "model": "judge-v2",
                    "base_url": "https://judge.example/v1",
                    "api_key_env": "JUDGE_KEY",
                },
            }
        )
    )
    command = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))

    assert 'judge_model.responses_api_models.openai_model.openai_model="judge-v2"' in command
    assert "nvflow.integrations.nemo_gym.runtime_binding" in command
    assert "finance_resources.resources_servers.finance.judge_model_server.name" not in command
    assert "${JUDGE_KEY}" in command


def test_gym_model_parameters_are_identical_across_deployments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gym_model = {
        "uses_reasoning_parser": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "vllm_serve_kwargs": {
            "tensor_parallel_size": 2,
            "max_model_len": 32768,
            "reasoning_parser": "qwen3",
            "tool_call_parser": "hermes",
        },
    }
    gym_deployed = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "gym",
                    "model": "/models/policy",
                    "num_gpus": 2,
                    "gym_model": deepcopy(gym_model),
                },
            }
        )
    )
    nvflow_deployed = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "nvflow",
                    "model": "/models/policy",
                    "num_gpus": 2,
                    "gym_model": deepcopy(gym_model),
                },
            }
        )
    )
    captured: list[dict[str, Any]] = []

    def _capture_server(config, cluster, *, role, **kwargs):
        captured.append(config)
        return _FakeServer(role)

    monkeypatch.setattr(native_rollout, "make_server_script", _capture_server)
    gym_command = "\n".join(_rendered_commands(build_rollout_jobs(gym_deployed, {}, "gym")[0]))
    build_rollout_jobs(nvflow_deployed, {}, "nvflow")

    assert gym_deployed.policy.gym_model == nvflow_deployed.policy.gym_model == gym_model
    assert captured[0]["max_model_len"] == 32768
    assert captured[0]["reasoning_parser"] == "qwen3"
    assert "vllm_serve_kwargs.max_model_len=32768" in gym_command
    assert "uses_reasoning_parser=true" in gym_command


def test_standalone_vllm_serializes_gym_native_mapping_values() -> None:
    arguments = build_vllm_server_args({"override_generation_config": {"temperature": 0.0}})

    assert arguments == "--override-generation-config '{\"temperature\":0.0}'"


def test_standalone_vllm_shell_quotes_scalar_values() -> None:
    arguments = build_vllm_server_args({"served_model_name": "model name; $(touch /tmp/not-run)"})

    assert shlex.split(arguments) == [
        "--served-model-name",
        "model name; $(touch /tmp/not-run)",
    ]


def test_hf_config_overrides_reach_vllm_without_writing_beside_the_model() -> None:
    from nvflow.integrations.nemo_gym.job_scripts import make_server_script

    script = make_server_script(
        {
            "model_path": "/hf_models/Qwen/Qwen3-4B",
            "num_gpus": 1,
            "max_model_len": 131072,
            "hf_config_overrides": {"rope_scaling": {"rope_type": "yarn", "factor": 3.2}},
        },
        {"executor": "none", "containers": {"vllm": "vllm-image"}},
    )

    arguments = shlex.split(str(script.inline).split("model_servers.serve", 1)[1])
    assert arguments[arguments.index("--model") + 1] == "/hf_models/Qwen/Qwen3-4B"
    overrides = arguments[arguments.index("--hf-overrides") + 1]
    assert json.loads(overrides) == {"rope_scaling": {"rope_type": "yarn", "factor": 3.2}}
    assert "overlay" not in str(script.inline)


def test_multi_node_vllm_on_mp_runs_the_launcher_on_every_node_without_ray() -> None:
    from nvflow.integrations.nemo_gym.job_scripts import make_server_script

    config = {"model_path": "/hf_models/large", "num_gpus": 4, "server_nodes": 2}
    cluster = {"executor": "none", "containers": {"vllm": "vllm-image"}}
    with_ray = make_server_script(config, cluster)
    without_ray = make_server_script({**config, "distributed_executor_backend": "mp"}, cluster)

    assert "ray start" in str(with_ray.inline)
    inline = str(without_ray.inline)
    assert "ray start" not in inline
    arguments = shlex.split(inline.split("model_servers.serve", 1)[1])
    assert arguments[:2] == ["--server-type", "vllm"]
    assert arguments[arguments.index("--num_nodes") + 1] == "2"
    assert arguments[arguments.index("--distributed-executor-backend") + 1] == "mp"
    assert arguments[arguments.index("--node_rank") + 1] == "${SLURM_PROCID:-0}"
    assert arguments[arguments.index("--dist_init_addr") + 1] == "${SLURM_MASTER_NODE:-localhost}"


def test_an_nvflow_deployed_server_exports_its_environment() -> None:
    from nvflow.integrations.nemo_gym.job_scripts import make_server_script

    config = {"model_path": "/hf_models/large", "num_gpus": 4, "server_nodes": 2}
    cluster = {"executor": "none", "containers": {"vllm": "vllm-image"}}
    environment = {"NCCL_MNNVL_ENABLE": 1, "HF_MODULES_CACHE": "/tmp/hf modules"}

    inline = str(make_server_script(config, cluster, environment=environment).inline)

    assert inline.startswith(
        "export HF_MODULES_CACHE='/tmp/hf modules' && export NCCL_MNNVL_ENABLE=1 && "
        "export NVFLOW_SERVER_ENV='HF_MODULES_CACHE NCCL_MNNVL_ENABLE' && "
    )
    with pytest.raises(ValueError, match="invalid variable names: BAD-NAME"):
        make_server_script(config, cluster, environment={"BAD-NAME": "1"})


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"BAD-NAME": "1"}, "invalid variable names: BAD-NAME"),
        ({"NCCL_MNNVL_ENABLE": True}, "NCCL_MNNVL_ENABLE' must be a string or number, not bool"),
        ({"HF_HOME": None}, "HF_HOME' must be a string or number, not NoneType"),
        ({"NVFLOW_SERVER_ENV": "HF_HOME"}, "can't set NVFLOW_SERVER_ENV; NVFlow sets it"),
    ],
)
def test_a_servers_environment_is_checked_when_the_config_is_parsed(
    environment: dict[str, Any], message: str
) -> None:
    policy = {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
        "gym_model": {"vllm_serve_env_vars": environment},
    }

    with pytest.raises(ValueError, match=message):
        parse_rollout_config(_config(models={"policy": policy}))


def test_rollouts_export_the_policy_servers_vllm_serve_env_vars() -> None:
    from nvflow.integrations.nemo_skills import portable_cluster_config

    policy = {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
        "gym_model": {
            "vllm_serve_kwargs": {"tensor_parallel_size": 4},
            "vllm_serve_env_vars": {"NCCL_MNNVL_ENABLE": "1"},
        },
    }
    params = parse_rollout_config(_config(models={"policy": policy}))

    first = build_rollout_jobs(params, portable_cluster_config(), "native")[0]

    assert "export NCCL_MNNVL_ENABLE=1 && " in "\n".join(_rendered_commands(first))


def test_hf_config_overrides_are_refused_for_sglang_servers() -> None:
    from nvflow.integrations.nemo_gym.job_scripts import make_server_script

    with pytest.raises(ValueError, match="only for vLLM"):
        make_server_script(
            {
                "model_path": "/hf_models/Qwen/Qwen3-4B",
                "num_gpus": 1,
                "hf_config_overrides": {"rope_scaling": {"rope_type": "yarn", "factor": 3.2}},
            },
            {"executor": "none", "containers": {"sglang": "sglang-image"}},
            server_type="sglang",
        )


@pytest.mark.parametrize(
    ("policy_deployment", "judge_deployment", "url_variable"),
    [
        ("gym", "nvflow", "NVFLOW_JUDGE_URL"),
        ("nvflow", "gym", "NVFLOW_POLICY_URL"),
    ],
)
def test_mixed_gym_and_nvflow_deployments_use_heterogeneous_groups(
    monkeypatch: pytest.MonkeyPatch,
    policy_deployment: str,
    judge_deployment: str,
    url_variable: str,
) -> None:
    monkeypatch.setattr(
        native_rollout,
        "make_server_script",
        lambda config, cluster, *, role, **kwargs: _FakeServer(role),
    )
    policy = {
        "deployment": policy_deployment,
        "model": "/models/policy",
        "num_gpus": 2 if policy_deployment == "gym" else 4,
        "gym_model": {
            "vllm_serve_kwargs": {"tensor_parallel_size": 2 if policy_deployment == "gym" else 4}
        },
    }
    judge = {
        "deployment": judge_deployment,
        "model": "/models/judge",
        "num_gpus": 2 if judge_deployment == "gym" else 4,
        "gym_model": {
            "return_token_id_information": False,
            "uses_reasoning_parser": False,
            "vllm_serve_env_vars": {"VLLM_RAY_DP_PACK_STRATEGY": "strict"},
            "vllm_serve_kwargs": {
                "data_parallel_size": 1,
                "tensor_parallel_size": 2 if judge_deployment == "gym" else 4,
                "pipeline_parallel_size": 1,
            },
        },
    }
    params = parse_rollout_config(_config(models={"policy": policy, "judge": judge}))

    first = build_rollout_jobs(params, {}, "mixed")[0]
    command = "\n".join(_rendered_commands(first))

    assert len(_groups(first)) == 2
    assert sorted(group.hardware.num_gpus for group in _groups(first)) == [2, 4]
    assert url_variable in command


def test_workflow_owned_gym_overrides_are_rendered_without_overlay_files() -> None:
    config = _config()
    config["environments"]["finance"]["gym"] = {
        "finance_resources": {
            "resources_servers": {
                "finance": {
                    "reward_mode": "scaled",
                    "optional_settings": {},
                    "retrieval_responses_create_params": {"temperature": 1.0},
                }
            }
        }
    }
    command = "\n".join(
        _rendered_commands(build_rollout_jobs(parse_rollout_config(config), {}, "native")[0])
    )

    assert '+finance_resources.resources_servers.finance.reward_mode="scaled"' in command
    assert (
        "+finance_resources.resources_servers.finance."
        "retrieval_responses_create_params.temperature=1.0"
    ) in command
    assert "+finance_resources.resources_servers.finance.optional_settings={}" in command


@pytest.mark.parametrize("field", ["agent_map", "fan_out", "num_repeats"])
def test_gym_overrides_cannot_change_native_rollout_cardinality(field: str) -> None:
    config = _config()
    config["environments"]["finance"]["gym"] = {field: {}}

    with pytest.raises(NativeRolloutConfigError, match="cardinality"):
        parse_rollout_config(config)


class _FakeServer:
    def __init__(self, role: str) -> None:
        self.role = role
        self.inline = f"serve-{role}"
        self.het_group_index = None
        self.span_group_nodes = True

    def set_inline(self, value: str) -> None:
        self.inline = value

    def hostname_ref(self) -> str:
        return f"{self.role}-host"


def test_nvflow_deployed_policy_and_judge_keep_separate_resource_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        native_rollout,
        "make_server_script",
        lambda config, cluster, *, role, **kwargs: _FakeServer(role),
    )
    params = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "nvflow",
                    "model": "/models/policy",
                    "num_gpus": 4,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
                },
                "judge": {
                    "deployment": "nvflow",
                    "model": "/models/judge",
                    "num_gpus": 2,
                    "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
                },
            }
        )
    )
    first = build_rollout_jobs(params, {}, "native")[0]

    assert [group.hardware.num_gpus for group in _groups(first)] == [4, 2]
    command = "\n".join(_rendered_commands(first))
    assert 'NVFLOW_POLICY_URL="http://$POLICY_HOST:$POLICY_PORT/v1"' in command
    assert 'NVFLOW_JUDGE_URL="http://$JUDGE_HOST:$JUDGE_PORT/v1"' in command


def test_service_port_files_are_scoped_per_engine() -> None:
    class Script:
        port = 8000
        inline = "python server.py --port 8000"

        def set_inline(self, command: str) -> None:
            self.inline = command

    script = Script()
    _wrap_server_with_dynamic_port(cast(Any, script), "policy", "/shared/logs", "job-0")

    assert "VLLM_PORT=$(find_free_port)" in script.inline
    assert 'if [ "${SLURM_NODEID:-0}" = "0" ]; then' in script.inline
    assert (
        'echo "$VLLM_PORT" > '
        '"/shared/logs/.vllm_port_policy_job-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"'
    ) in script.inline
    assert 'echo "$VLLM_PORT" > "/shared/logs/.vllm_port_policy_job-0.txt"' in script.inline
    assert cast(Any, script).nvflow_readiness == (
        "files:/shared/logs/.vllm_host_policy_job-0.txt,/shared/logs/.vllm_port_policy_job-0.txt"
    )


def _served_port_script(tmp_path: Path, log_dir: Path) -> Any:
    class Script:
        port = 8000
        inline = f"echo --port 8000 > {tmp_path}/served.txt"

        def set_inline(self, command: str) -> None:
            self.inline = command

    script = Script()
    _wrap_server_with_dynamic_port(cast(Any, script), "policy", str(log_dir), "job-0")
    return script


def test_supplied_ray_service_publishes_readiness_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvflow.integrations.ray_jobs.worker import run_payload

    log_dir = tmp_path / "attempts" / "attempt-0" / "logs"
    script = _served_port_script(tmp_path, log_dir)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_NODEID", raising=False)

    run_payload(
        {
            "task_id": "rollout.0",
            "log_path": str(tmp_path / "rollout.log"),
            "commands": [{"command": script.inline}],
        }
    )

    port = (log_dir / ".vllm_port_policy_job-0.txt").read_text(encoding="utf-8").strip()
    assert (tmp_path / "served.txt").read_text(encoding="utf-8").strip() == f"--port {port}"
    assert (log_dir / ".vllm_host_policy_job-0.txt").read_text(encoding="utf-8").strip()


def test_supplied_ray_service_fails_fast_when_readiness_cannot_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvflow.integrations.ray_jobs.worker import run_payload

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("", encoding="utf-8")
    script = _served_port_script(tmp_path, blocked / "logs")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="exit code 1"):
        run_payload(
            {
                "task_id": "rollout.0",
                "log_path": str(tmp_path / "rollout.log"),
                "commands": [{"command": script.inline}],
            }
        )
    assert not (tmp_path / "served.txt").exists()


def _direct_slurm_environment(**slurm: str) -> dict[str, str]:
    inherited = {
        key: value
        for key, value in os.environ.items()
        if key not in {"NVFLOW_ENGINE", "SLURM_RESTART_COUNT"}
    }
    return inherited | {"SLURM_JOB_ID": "4242", "SLURM_NODEID": "0", **slurm}


def test_direct_slurm_service_publishes_per_job_port(tmp_path: Path) -> None:
    script = _served_port_script(tmp_path, tmp_path)

    subprocess.run(["bash", "-c", script.inline], env=_direct_slurm_environment(), check=True)

    port = (tmp_path / ".vllm_port_policy_job-0_4242_0.txt").read_text(encoding="utf-8").strip()
    assert (tmp_path / "served.txt").read_text(encoding="utf-8").strip() == f"--port {port}"
    assert not (tmp_path / ".vllm_host_policy_job-0.txt").exists()


def test_requeued_slurm_client_waits_for_its_own_run_port(tmp_path: Path) -> None:
    # A requeued job keeps its ID, and its client can start before its server.
    (tmp_path / ".vllm_port_policy_job-0_4242_0.txt").write_text("1111\n", encoding="utf-8")
    preamble = _read_server_addresses(
        str(tmp_path), [ServerAddress("POLICY", "Policy", "policy", "job-0", "localhost")]
    )
    client_port = tmp_path / "client_port.txt"
    requeued = _direct_slurm_environment(SLURM_RESTART_COUNT="1")

    client = subprocess.Popen(
        ["bash", "-c", f'{preamble}echo "$POLICY_PORT" > {shlex.quote(str(client_port))}'],
        env=requeued,
    )
    subprocess.run(
        ["bash", "-c", _served_port_script(tmp_path, tmp_path).inline], env=requeued, check=True
    )
    assert client.wait(timeout=30) == 0

    port = (tmp_path / ".vllm_port_policy_job-0_4242_1.txt").read_text(encoding="utf-8").strip()
    assert client_port.read_text(encoding="utf-8").strip() == port != "1111"
    assert (tmp_path / "served.txt").read_text(encoding="utf-8").strip() == f"--port {port}"


def test_endpoint_preamble_resolves_hosts_per_engine() -> None:
    preamble = _read_server_addresses(
        "/shared/logs",
        [
            ServerAddress(
                "JUDGE", "Judge", "judge", "job-0", "${SLURM_MASTER_NODE_HET_GROUP_1:-localhost}"
            )
        ],
    )
    supplied_ray, direct_slurm = preamble.split("\nelse\n")

    assert "POLICY_" not in preamble
    assert '"/shared/logs/.vllm_port_judge_job-0.txt"' in supplied_ray
    assert '"/shared/logs/.vllm_host_judge_job-0.txt"' in supplied_ray
    assert (
        '"/shared/logs/.vllm_port_judge_job-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"'
    ) in direct_slurm
    assert 'JUDGE_HOST="${SLURM_MASTER_NODE_HET_GROUP_1:-localhost}"' in direct_slurm
    assert _read_server_addresses("/shared/logs", []) == ""


def test_nvflow_deployment_selects_server_engine_and_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected: dict[str, str] = {}

    def _capture_server(config, cluster, *, role, server_type, **kwargs):
        selected.update(role=role, server_type=server_type)
        return _FakeServer(role)

    monkeypatch.setattr(native_rollout, "make_server_script", _capture_server)
    params = parse_rollout_config(
        _config(
            models={
                "policy": {
                    "deployment": "nvflow",
                    "server_type": "sglang",
                    "container": "sglang-custom",
                    "model": "/models/policy",
                    "num_gpus": 4,
                }
            }
        )
    )
    first = build_rollout_jobs(params, {}, "sglang")[0]

    assert selected == {"role": "policy", "server_type": "sglang"}
    assert _groups(first)[0].commands[0].container == "sglang-custom"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("num_random_seeds", 3, "legacy Gym rollout fields"),
        ("starting_seed", 0, "legacy Gym rollout fields"),
        ("rerun_done", False, "legacy Gym rollout fields"),
        ("policy_vllm", {}, "legacy Gym rollout fields"),
    ],
)
def test_removed_legacy_fields_fail_with_migration_error(
    field: str,
    value: object,
    message: str,
) -> None:
    config = _config()
    config["rollout"][field] = value
    with pytest.raises(NativeRolloutConfigError, match=message):
        parse_rollout_config(config)


def test_removed_postprocess_container_points_to_dataset_selection_container() -> None:
    config = _config()
    config["postprocess_container"] = "nemo-skills"

    with pytest.raises(NativeRolloutConfigError, match="dataset_selection_container"):
        parse_rollout_config(config)


@pytest.mark.parametrize(
    ("removed", "replacement"),
    [
        ("profile_selection", "dataset_selection"),
        ("profile_selection_container", "dataset_selection_container"),
    ],
)
def test_removed_profile_selection_contract_has_no_alias(
    removed: str,
    replacement: str,
) -> None:
    config = _config()
    config[removed] = {}

    with pytest.raises(NativeRolloutConfigError, match=replacement):
        parse_rollout_config(config)


def test_managed_vllm_container_must_come_from_workflow_config() -> None:
    config = _config(
        models={
            "policy": {
                "deployment": "nvflow",
                "model": "/models/policy",
                "num_gpus": 1,
            }
        }
    )
    config.pop("vllm_container")

    with pytest.raises(NativeRolloutConfigError, match="'vllm_container' is required"):
        parse_rollout_config(config)

    external = _config()
    external.pop("vllm_container")
    assert parse_rollout_config(external).vllm_container is None


def test_removed_prepare_data_dir_is_rejected() -> None:
    config = _config()
    config["prepare_data_dir"] = "/prepared"
    with pytest.raises(NativeRolloutConfigError, match="was removed"):
        parse_rollout_config(config)


def test_removed_model_mode_is_not_accepted_as_a_deployment_alias() -> None:
    config = _config(
        models={
            "policy": {
                "mode": "native",
                "model": "/models/policy",
                "num_gpus": 2,
            }
        }
    )

    with pytest.raises(NativeRolloutConfigError, match=r"unknown .* field.*mode"):
        parse_rollout_config(config)


def test_static_job_rendering_is_deterministic() -> None:
    config = _config()
    first = build_rollout_jobs(parse_rollout_config(config), {}, "native")
    second = build_rollout_jobs(parse_rollout_config(deepcopy(config)), {}, "native")

    assert [job["name"] for job in first] == [job["name"] for job in second]
    assert [_rendered_commands(job) for job in first] == [_rendered_commands(job) for job in second]


def test_rollout_fingerprint_is_deterministic_and_behavior_sensitive() -> None:
    original_config = _config()
    original = parse_rollout_config(original_config)
    equivalent = parse_rollout_config(deepcopy(original_config))
    changed_config = deepcopy(original_config)
    changed_config["environments"]["finance"]["gym"] = {
        "observability_enabled": True,
        "model_call_capture_dir": "/outputs/collect/finance/captures/model-calls",
    }
    changed = parse_rollout_config(changed_config)

    assert native_rollout._rollout_config_sha256(original) == (
        native_rollout._rollout_config_sha256(equivalent)
    )
    assert native_rollout._rollout_config_sha256(original) != (
        native_rollout._rollout_config_sha256(changed)
    )


def test_a_resumed_rollout_may_resize_or_reschedule_without_changing_its_fingerprint() -> None:
    def policy(**serve: object) -> dict[str, Any]:
        return {
            "deployment": "nvflow",
            "model": "/models/policy",
            "num_gpus": 4,
            "gym_model": {
                "vllm_serve_kwargs": {"tensor_parallel_size": 4, "max_model_len": 32768, **serve}
            },
        }

    def fingerprint(config: dict[str, Any]) -> str:
        return native_rollout._rollout_config_sha256(parse_rollout_config(config))

    base = fingerprint(_config(models={"policy": policy()}))
    resized: dict[str, Any] = {
        **policy(tensor_parallel_size=8, max_num_seqs=128),
        "server_nodes": 2,
    }
    resized["gym_model"]["vllm_serve_env_vars"] = {"NCCL_MNNVL_ENABLE": "1"}
    waiting = _config(models={"policy": policy()})
    waiting["environments"]["finance"]["gym"] = {"model_endpoint_readiness_timeout_seconds": 3600}

    rescheduled = _config(
        models={"policy": policy()}, num_samples_in_parallel=128, dependent_jobs=3
    )
    assert fingerprint(rescheduled) == base
    assert fingerprint(_config(models={"policy": resized})) == base
    assert fingerprint(waiting) == base
    assert fingerprint(_config(models={"policy": policy(max_model_len=65536)})) != base
    assert fingerprint(_config(models={"policy": policy(load_format="dummy")})) != base
    resampled = _config(models={"policy": policy()}, responses_create_params={"temperature": 1.0})
    assert fingerprint(resampled) != base


def _with_gym_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    config["environments"]["finance"]["gym"] = overrides
    return config


def test_the_nvflow_settings_fingerprint_leaves_out_only_gym_overrides() -> None:
    def fingerprints(config: dict[str, Any]) -> tuple[str, str]:
        params = parse_rollout_config(config)
        return (
            native_rollout._rollout_config_sha256(params),
            native_rollout._nvflow_settings_sha256(params),
        )

    timeout = {
        "finance_agent": {"responses_api_agents": {"finance_agent": {"tool_call_timeout": 300}}}
    }
    longer = deepcopy(timeout)
    longer["finance_agent"]["responses_api_agents"]["finance_agent"]["tool_call_timeout"] = 3600
    full, settings = fingerprints(_with_gym_overrides(_config(), timeout))

    gym_full, gym_settings = fingerprints(_with_gym_overrides(_config(), longer))
    assert (gym_full != full, gym_settings == settings) == (True, True)
    for changed in (
        _config(num_repeats=5),
        _config(responses_create_params={"temperature": 1.0}),
        _config(input_data="/data/other.jsonl"),
    ):
        changed_full, changed_settings = fingerprints(_with_gym_overrides(changed, timeout))
        assert (changed_full != full, changed_settings != settings) == (True, True)
    rescheduled = _with_gym_overrides(
        _config(num_samples_in_parallel=128, dependent_jobs=3), timeout
    )
    assert fingerprints(rescheduled) == (full, settings)


def test_prepare_passes_the_nvflow_settings_and_the_chunks_gym_run_manifest() -> None:
    params = parse_rollout_config(_config())
    collect = "\n".join(_rendered_commands(build_rollout_jobs(params, {}, "native")[0]))
    run_manifest = run_manifest_path_for(native_rollout._shard_artifacts(params, 0).rollouts)

    assert f"--nvflow-settings-sha256 {native_rollout._nvflow_settings_sha256(params)}" in collect
    assert f"--gym-run-manifest {run_manifest}" in collect


def test_runs_recorded_under_the_legacy_fingerprint_keep_resuming() -> None:
    params = parse_rollout_config(_config())
    legacy = native_rollout._legacy_rollout_config_sha256(params)
    jobs = build_rollout_jobs(params, {}, "native")
    collect = "\n".join(_rendered_commands(jobs[0]))
    analyze = _groups(jobs[-1])[0].commands[0].script.cmd
    probes: list[dict[str, Any]] = []

    class _RecordingFilesystem:
        def batch_completion_matches(self, batch: list[dict[str, Any]]) -> list[bool]:
            probes.extend(batch)
            return [False] * len(batch)

    native_rollout._completed_chunks(params, cast(Any, _RecordingFilesystem()))

    # What runs started before resizing on resume recorded for this configuration.
    assert legacy == "a4206f8ac7fd02ff451681713811efed0ba9ed218fe6c5bc897bda3749ef699d"
    assert legacy != native_rollout._rollout_config_sha256(params)
    assert f"--accept-rollout-config-sha256 {legacy}" in collect
    assert f"--accept-behavior-sha256 {legacy}" in collect
    assert f"--accept-manifest-behavior-sha256 {legacy}" in analyze
    analysis_legacy = native_rollout._analysis_config_sha256(params, legacy)
    assert f"--accept-behavior-sha256 {analysis_legacy}" in analyze
    assert [probe["accepted_behavior_sha256"] for probe in probes] == [[legacy], [legacy]]
    assert [probe["accepted_manifest_behavior_sha256"] for probe in probes] == [[legacy], [legacy]]


def test_report_options_reach_the_report_and_its_analysis_fingerprint() -> None:
    plain = parse_rollout_config(_config(num_repeats=1), report_module="reports.split")
    strict = parse_rollout_config(
        _config(num_repeats=1), report_module="reports.split", report_options={"pass_rate": 0.5}
    )
    analyze = "\n".join(_rendered_commands(build_rollout_jobs(strict, {}, "native")[-1]))

    assert """--options '{"pass_rate": 0.5}'""" in analyze
    assert "--options" not in "\n".join(
        _rendered_commands(build_rollout_jobs(plain, {}, "native")[-1])
    )
    sha = native_rollout._analysis_config_sha256
    assert sha(plain) == sha(
        parse_rollout_config(_config(num_repeats=1), report_module="reports.split")
    )
    assert sha(plain) != sha(strict)


def test_analysis_fingerprint_tracks_report_and_blade_configuration() -> None:
    original = parse_rollout_config(_config(), report_module="reports.v1")
    changed = _config()
    changed["blade"] = {"enabled": True, "command": "blade analyze"}
    updated = parse_rollout_config(changed, report_module="reports.v2")

    assert native_rollout._rollout_config_sha256(original) == (
        native_rollout._rollout_config_sha256(updated)
    )
    assert native_rollout._analysis_config_sha256(original) != (
        native_rollout._analysis_config_sha256(updated)
    )


@pytest.mark.parametrize(
    ("model", "container_affects_fingerprint"),
    [
        (
            {
                "deployment": "external",
                "model": "policy",
                "base_url": "https://policy.example/v1",
            },
            False,
        ),
        (
            {
                "deployment": "gym",
                "model": "/models/policy",
                "num_gpus": 1,
                "gym_model": {
                    "vllm_serve_kwargs": {
                        "tensor_parallel_size": 1,
                    }
                },
            },
            False,
        ),
        (
            {
                "deployment": "nvflow",
                "server_type": "sglang",
                "model": "/models/policy",
                "num_gpus": 1,
            },
            False,
        ),
        (
            {
                "deployment": "nvflow",
                "model": "/models/policy",
                "num_gpus": 1,
            },
            True,
        ),
        (
            {
                "deployment": "nvflow",
                "container": "policy-vllm",
                "model": "/models/policy",
                "num_gpus": 1,
            },
            False,
        ),
    ],
)
def test_rollout_fingerprint_hashes_only_effective_vllm_container(
    model: dict[str, Any],
    container_affects_fingerprint: bool,
) -> None:
    first_config = _config(models={"policy": model})
    first_config["vllm_container"] = "vllm-a"
    second_config = deepcopy(first_config)
    second_config["vllm_container"] = "vllm-b"

    first = native_rollout._rollout_config_sha256(parse_rollout_config(first_config))
    second = native_rollout._rollout_config_sha256(parse_rollout_config(second_config))

    assert (first != second) is container_affects_fingerprint


_FAKE_GYM = """\
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
assert args[:2] == ["eval", "run"], args
output = Path(args[args.index("--output") + 1])
repeats = int(args[args.index("--num-repeats") + 1])
prepared = output.with_suffix("") / "preprocessed_datasets" / "train.jsonl"
materialized = output.with_stem(output.stem + "_materialized_inputs").with_suffix(".jsonl")
rows = [json.loads(line) for line in prepared.read_text().splitlines()]
expanded = []
for source_index, row in enumerate(rows):
    task_index = row.get("_ng_task_index", source_index)
    for rollout_index in range(repeats):
        expanded.append({**row, "_ng_task_index": task_index, "_ng_rollout_index": rollout_index})
materialized.parent.mkdir(parents=True, exist_ok=True)
materialized.write_text("".join(json.dumps(row) + "\\n" for row in expanded))
existing = {}
if output.exists():
    existing = {
        (row["_ng_task_index"], row["_ng_rollout_index"]): row
        for row in map(json.loads, output.read_text().splitlines())
    }
for row in expanded:
    existing.setdefault(
        (row["_ng_task_index"], row["_ng_rollout_index"]),
        {**row, "reward": 1.0},
    )
output.write_text("".join(json.dumps(row) + "\\n" for row in existing.values()))
with open(os.environ["FAKE_GYM_LOG"], "a") as log:
    log.write("run\\n")
"""


def _bind_fake_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_rollout, "CONTAINER_CODE_DIR", str(Path.cwd()))

    def fake_runtime_binding(**kwargs: Any) -> str:
        output = Path(kwargs["output_config"])
        content = (
            "finance_agent:\n"
            "  responses_api_agents:\n"
            "    finance_agent:\n"
            "      datasets:\n"
            "        - name: nvflow\n"
            "          type: train\n"
            "          jsonl_fpath: generated\n"
        )
        return (
            f"mkdir -p {shlex.quote(str(output.parent))} && "
            f"printf %s {shlex.quote(content)} > {shlex.quote(str(output))}"
        )

    monkeypatch.setattr(
        native_rollout,
        "render_runtime_binding_command",
        fake_runtime_binding,
    )


def _run_fake_collection(tmp_path: Path, params: Any) -> subprocess.CompletedProcess[str]:
    fake_gym = tmp_path / "fake_gym.py"
    fake_gym.write_text(_FAKE_GYM, encoding="utf-8")
    script = native_rollout._collection_script(
        params,
        0,
        params.policy.base_url,
        None,
        port_preamble="",
    )
    shell = (
        f'gym() {{ python3 {fake_gym} "$@"; }}\n'
        'cd() { command cd "$NVFLOW_TEST_CWD"; }\n' + script
    )
    environment = {
        **os.environ,
        "FAKE_GYM_LOG": str(tmp_path / "gym.log"),
        "NVFLOW_TEST_CWD": str(Path.cwd()),
    }
    return subprocess.run(
        ["bash", "-c", shell], env=environment, capture_output=True, text=True, check=False
    )


def _single_chunk_params(tmp_path: Path, source: Path, gym: dict[str, Any] | None = None) -> Any:
    config = _config(
        input_data=str(source),
        num_repeats=2,
        num_chunks=1,
        dependent_jobs=1,
        max_num_samples=None,
    )
    config["output_dir"] = str(tmp_path / "run")
    if gym is not None:
        config["environments"]["finance"]["gym"] = gym
    return parse_rollout_config(config)


def _tool_timeout(seconds: int) -> dict[str, Any]:
    return {
        "finance_agent": {"responses_api_agents": {"finance_agent": {"tool_call_timeout": seconds}}}
    }


def _partial_chunk(
    tmp_path: Path,
    source: Path,
    params: Any,
    nvflow_settings_sha256: str | None = None,
) -> Path:
    layout = NativeGymOutputLayout.collection(tmp_path / "run")
    partial = Path(layout.chunk_artifacts(0).rollouts)
    partial.parent.mkdir(parents=True)
    prepare_input_shard(
        source,
        partial.with_suffix("") / "preprocessed_datasets" / "train.jsonl",
        Path(layout.chunk_manifest(0)),
        chunk_index=0,
        num_chunks=1,
        num_repeats=2,
        rollout_config_sha256=native_rollout._rollout_config_sha256(params),
        nvflow_settings_sha256=nvflow_settings_sha256,
    )
    partial.write_text(
        '{"_ng_task_index":0,"_ng_rollout_index":0,"reward":0.25}\n',
        encoding="utf-8",
    )
    return partial


def test_generated_leaf_command_executes_and_resumes_with_fake_gym(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text('{"uuid":"a"}\n{"uuid":"b"}\n', encoding="utf-8")
    params = _single_chunk_params(tmp_path, source)
    _bind_fake_runtime(monkeypatch)
    layout = NativeGymOutputLayout.collection(tmp_path / "run")
    rollouts = _partial_chunk(tmp_path, source, params)

    for _ in range(2):
        result = _run_fake_collection(tmp_path, params)
        assert result.returncode == 0, result.stderr

    dataset_config = (Path(layout.chunk_outputs_dir(0)) / "dataset_config.yaml").read_text()
    assert "finance_agent:" in dataset_config
    assert "responses_api_agents:" in dataset_config
    assert "jsonl_fpath:" in dataset_config
    assert len(rollouts.read_text().splitlines()) == 4
    assert '"reward": 0.25' in rollouts.read_text()
    assert Path(layout.chunk_artifacts(0).completion).is_file()
    assert (tmp_path / "gym.log").read_text().splitlines() == ["run"]


@pytest.mark.parametrize("gym_checks_settings", [True, False])
def test_a_partial_chunk_resumes_after_a_gym_only_change_when_its_gym_checks_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gym_checks_settings: bool,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text('{"uuid":"a"}\n{"uuid":"b"}\n', encoding="utf-8")
    original = _single_chunk_params(tmp_path, source, _tool_timeout(300))
    changed = _single_chunk_params(tmp_path, source, _tool_timeout(3600))
    _bind_fake_runtime(monkeypatch)
    rollouts = _partial_chunk(
        tmp_path,
        source,
        original,
        nvflow_settings_sha256=native_rollout._nvflow_settings_sha256(original),
    )
    partial = rollouts.read_text()
    if gym_checks_settings:
        Path(run_manifest_path_for(rollouts)).write_text("{}", encoding="utf-8")

    result = _run_fake_collection(tmp_path, changed)

    if gym_checks_settings:
        assert result.returncode == 0, result.stderr
        assert len(rollouts.read_text().splitlines()) == 4
        assert '"reward": 0.25' in rollouts.read_text()
    else:
        assert result.returncode != 0
        assert "only Gym settings changed" in result.stderr
        assert rollouts.read_text() == partial


def test_a_finished_chunk_rechecks_once_after_a_gym_only_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text('{"uuid":"a"}\n{"uuid":"b"}\n', encoding="utf-8")
    original = _single_chunk_params(tmp_path, source, _tool_timeout(300))
    changed = _single_chunk_params(tmp_path, source, _tool_timeout(3600))
    _bind_fake_runtime(monkeypatch)
    log = tmp_path / "gym.log"
    rollouts = Path(NativeGymOutputLayout.collection(tmp_path / "run").chunk_artifacts(0).rollouts)

    assert _run_fake_collection(tmp_path, original).returncode == 0
    Path(run_manifest_path_for(rollouts)).write_text("{}", encoding="utf-8")
    finished = rollouts.read_text()
    for _ in range(2):
        result = _run_fake_collection(tmp_path, changed)
        assert result.returncode == 0, result.stderr

    assert log.read_text().splitlines() == ["run", "run"]
    assert rollouts.read_text() == finished


def _run_with_startup_retry(tmp_path: Path, then: str) -> tuple[int, int, str]:
    from pathlib import PurePosixPath

    rollouts = tmp_path / "rollouts.jsonl"
    attempts = tmp_path / "attempts"
    command = (
        f"( n=$(( $(cat {attempts} 2>/dev/null || echo 0) + 1 )); echo $n > {attempts}; "
        + then.format(rollouts=rollouts)
        + " )"
    )
    script = (
        "set -euo pipefail\nfind_free_port() { echo 12345; }\n"
        + native_rollout._with_startup_retry(command, PurePosixPath(rollouts.as_posix()))
    )
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_GYM_RETRY_DELAY": "0"},
        capture_output=True,
        text=True,
    )
    return result.returncode, int(attempts.read_text()), result.stderr


def test_gym_that_exits_during_startup_is_started_again(tmp_path: Path) -> None:
    status, attempts, stderr = _run_with_startup_retry(tmp_path, '[ "$n" -ge 3 ]')

    assert (status, attempts) == (0, 3)
    assert "starting it again (attempt 3 of 3)" in stderr


def test_gym_that_fails_after_collecting_is_not_started_again(tmp_path: Path) -> None:
    status, attempts, _stderr = _run_with_startup_retry(
        tmp_path, "echo '{{}}' >> {rollouts}; exit 7"
    )

    assert (status, attempts) == (7, 1)


def test_gym_startup_gives_up_after_three_attempts(tmp_path: Path) -> None:
    status, attempts, _stderr = _run_with_startup_retry(tmp_path, "exit 5")

    assert (status, attempts) == (5, 3)


_CURL_FAKE = (
    'curl() { local url="${@: -1}" host; host="${url#http://}"; host="${host%%:*}"; '
    '[ ! -e "$DOWN/$host" ]; }\n'
)


def _watched_script(
    tmp_path: Path,
    gym: str,
    judges: int,
    *,
    shared: bool = False,
    choose: bool = False,
    interval: float = 0.2,
) -> tuple[str, Path, Path]:
    """Return a script running a fake Gym beside the server watcher.

    A server is down while ``$DOWN/<host>`` exists, and its step has recorded its
    exit once ``$DOWN/<host>.exited`` does, as in a job with judges. *choose*
    starts Gym with the judges that answer, as a client with several does.
    """
    from pathlib import PurePosixPath

    down = tmp_path / "down"
    down.mkdir(exist_ok=True)
    attempts = tmp_path / "attempts"
    fake_gym = tmp_path / "gym.sh"
    fake_gym.write_text(
        f"n=$(( $(cat {attempts} 2>/dev/null || echo 0) + 1 )); echo $n > {attempts}\n{gym}\n"
    )
    hosts = [f"judge{index}" for index in range(judges)]
    urls = [f"http://{host}:8000/v1" for host in hosts]
    exits = [f"{down}/{host}.exited" for host in hosts]
    watcher = native_rollout._server_watcher(
        "http://policy:8000/v1",
        urls,
        policy_exit=f"{down}/policy.exited" if shared else None,
        judge_exits=exits if shared else (),
        interval=interval,
        misses=2,
        startup_poll=0.1,
    )
    if choose:
        # bash counts whole seconds, so the grace may end up to a second early.
        watcher += "\n" + native_rollout._choose_judges(urls, exits, grace=2, limit=5, poll=0.1)
    script = (
        "set -euo pipefail\nfind_free_port() { echo 12345; }\n"
        + _CURL_FAKE
        + native_rollout._with_startup_retry(
            f"bash {fake_gym}", PurePosixPath((tmp_path / "rollouts.jsonl").as_posix()), watcher
        )
    )
    return script, down, attempts


def _run_watched(
    tmp_path: Path,
    gym: str,
    judges: int,
    down_at_start: tuple[str, ...] = (),
    *,
    shared: bool = False,
    choose: bool = False,
    retry_delay: str = "0",
    interval: float = 0.2,
) -> tuple[int, int, str]:
    script, down, attempts = _watched_script(
        tmp_path, gym, judges, shared=shared, choose=choose, interval=interval
    )
    for host in down_at_start:
        (down / host).touch()
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_GYM_RETRY_DELAY": retry_delay, "DOWN": str(down)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.returncode, int(attempts.read_text()), result.stderr


_CHUNK_STOPPED = native_rollout.CHUNK_STOPPED_EXIT_STATUS
_SERVERS_DOWN = native_rollout.SERVERS_DOWN_EXIT_STATUS


@pytest.mark.parametrize(
    ("gym", "judges", "down_at_start", "status", "message"),
    [
        ('sleep 0.5; touch "$DOWN/policy"; exec sleep 30', 1, (), _CHUNK_STOPPED, "the policy stopped answering; stopping this chunk"),
        ('sleep 0.5; touch "$DOWN/judge0"; exec sleep 30', 1, (), _SERVERS_DOWN, "the judge stopped answering; ending the job"),
        ('sleep 0.5; touch "$DOWN/judge0" "$DOWN/judge1"; exec sleep 30', 2, (), _SERVERS_DOWN, "every judge stopped answering; ending the job"),
        ('sleep 0.5; touch "$DOWN/policy" "$DOWN/judge0"; exec sleep 30', 1, (), _SERVERS_DOWN, "the judge stopped answering; ending the job"),
        ('sleep 0.5; touch "$DOWN/policy"; exec sleep 30', 2, ("judge1",), _CHUNK_STOPPED, "the policy stopped answering"),
    ],
    ids=["policy", "only-judge", "every-judge", "policy-and-judge", "policy-beside-a-judge-that-never-answered"],
)  # fmt: skip
def test_a_server_that_stops_answering_stops_the_chunk_or_ends_the_job_without_a_restart(
    tmp_path: Path, gym: str, judges: int, down_at_start: tuple[str, ...], status: int, message: str
) -> None:
    code, attempts, stderr = _run_watched(tmp_path, gym, judges, down_at_start)

    assert (code, attempts) == (status, 1)
    assert message in stderr


@pytest.mark.parametrize(
    ("gym", "judges", "down_at_start", "status", "message"),
    [
        ('touch "$DOWN/policy.exited"; exec sleep 30', 1, ("policy",), _CHUNK_STOPPED, "the policy exited; stopping this chunk"),
        ('sleep 0.5; touch "$DOWN/judge0" "$DOWN/judge1" "$DOWN/judge0.exited" "$DOWN/judge1.exited"; exec sleep 30', 2, (), _SERVERS_DOWN, "every judge exited; ending the job"),
    ],
    ids=["policy-before-it-answered", "every-judge"],
)  # fmt: skip
def test_a_server_whose_step_records_its_exit_is_acted_on_without_waiting_for_health_checks(
    tmp_path: Path, gym: str, judges: int, down_at_start: tuple[str, ...], status: int, message: str
) -> None:
    code, attempts, stderr = _run_watched(tmp_path, gym, judges, down_at_start, shared=True)

    assert (code, attempts) == (status, 1)
    assert message in stderr


def test_an_exit_between_health_checks_is_acted_on_before_the_next(tmp_path: Path) -> None:
    import time

    started = time.monotonic()
    code, attempts, stderr = _run_watched(
        tmp_path,
        'sleep 0.5; touch "$DOWN/policy.exited"; exec sleep 30',
        1,
        shared=True,
        interval=30,
    )

    assert (code, attempts, time.monotonic() - started < 10) == (_CHUNK_STOPPED, 1, True)
    assert "the policy exited; stopping this chunk" in stderr


def test_a_stop_while_gym_starts_stops_gym(tmp_path: Path) -> None:
    import time

    # The policy exits while the client picks Gym's port, after the check at the top of
    # the loop, and the stop lands before Gym starts.
    script, down, _attempts = _watched_script(tmp_path, "exec sleep 30", 1, shared=True)
    script = script.replace(
        "find_free_port() { echo 12345; }",
        'find_free_port() { touch "$DOWN/policy.exited"; sleep 1; echo 12345; }',
    )
    (down / "policy").touch()
    started = time.monotonic()
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_GYM_RETRY_DELAY": "0", "DOWN": str(down)},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (result.returncode, time.monotonic() - started < 10) == (_CHUNK_STOPPED, True)


def test_the_policys_and_the_judges_misses_are_counted_apart(tmp_path: Path) -> None:
    # The policy misses every other check and the judge the checks between: neither
    # misses two in a row.
    watcher = native_rollout._server_watcher(
        "http://policy:8000/v1", ["http://judge0:8000/v1"], interval=0.1, misses=2, startup_poll=0.1
    )
    result = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            'curl() { local url="${@: -1}" host n; host="${url#http://}"; host="${host%%:*}"; '
            'n=$(( $(cat "$CALLS/$host" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$CALLS/$host"; '
            'if [ "$host" = policy ]; then [ $((n % 2)) -eq 1 ]; else [ "$n" -eq 1 ] || [ $((n % 2)) -eq 0 ]; fi; }\n'
            f"{watcher}\nsleep 1.5 & NVFLOW_SCRIPT_PID=$!\nnvflow_watch_servers\n",
        ],
        env={**os.environ, "CALLS": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert "Health check failed (1/2): the policy" in result.stderr
    assert "Health check failed (1/2): the judge" in result.stderr
    assert "stopped answering" not in result.stderr


@pytest.mark.parametrize(
    ("gym", "judges", "down_at_start", "shared"),
    [
        ('sleep 0.5; touch "$DOWN/judge0"; sleep 1.5', 2, (), False),
        ('sleep 0.5; touch "$DOWN/judge0" "$DOWN/judge0.exited"; sleep 1.5', 2, (), True),
        ("sleep 1.5", 1, (), False),
        ("sleep 1.5", 1, ("policy",), False),
    ],
    ids=["one-of-two-judges-down", "one-of-two-judges-exited", "all-healthy", "never-answered-yet"],
)
def test_the_job_keeps_running_while_its_servers_answer(
    tmp_path: Path, gym: str, judges: int, down_at_start: tuple[str, ...], shared: bool
) -> None:
    assert _run_watched(tmp_path, gym, judges, down_at_start, shared=shared)[:2] == (0, 1)


def test_a_stop_between_startup_attempts_ends_the_script_without_another(tmp_path: Path) -> None:
    # Gym fails before collecting; the watcher's stop lands during the pause before the retry.
    gym = '( sleep 0.2; kill -USR1 "$PPID" ) & exit 3'

    status, attempts, _stderr = _run_watched(tmp_path, gym, 1, retry_delay="1")

    assert (status, attempts) == (_SERVERS_DOWN, 1)


def test_ctrl_c_reaches_gym_and_the_script_waits_for_it_to_stop(tmp_path: Path) -> None:
    import signal
    import time

    gym = f"trap 'sleep 0.3; touch {tmp_path}/gym-stopped; exit 130' INT\nsleep 30 & wait"
    script, down, _attempts = _watched_script(tmp_path, gym, 1)
    process = subprocess.Popen(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_GYM_RETRY_DELAY": "0", "DOWN": str(down)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        time.sleep(1)
        os.killpg(process.pid, signal.SIGINT)
        assert process.wait(timeout=20) == 130
        assert (tmp_path / "gym-stopped").exists()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)


def _run_watcher_alone(script: str) -> tuple[str, float]:
    import time

    watcher = native_rollout._server_watcher(
        "http://policy:8000/v1", [], interval=30, startup_poll=0.1
    )
    started = time.monotonic()
    result = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\ncurl() {{ return 0; }}\n{watcher}\n{script}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.stdout.strip(), time.monotonic() - started


def test_the_watcher_ends_when_its_client_is_gone() -> None:
    # The client runs for a moment; the watcher is still waiting for its policy then.
    output, elapsed = _run_watcher_alone(
        "curl() { return 1; }\nsleep 0.3 & NVFLOW_SCRIPT_PID=$!\nnvflow_watch_servers\necho ended"
    )

    assert (output, elapsed < 10) == ("ended", True)


def test_stopping_the_watcher_takes_its_sleep_with_it() -> None:
    # Asleep for 30 s between checks; a sleep left behind would hold the output open.
    output, elapsed = _run_watcher_alone(
        "NVFLOW_SCRIPT_PID=$$\nnvflow_watch_servers &\nWATCH=$!\n"
        "sleep 0.5; kill $WATCH; wait $WATCH || true\necho stopped"
    )

    assert (output, elapsed < 10) == ("stopped", True)


def test_the_client_watches_only_the_servers_nvflow_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        native_rollout,
        "make_server_script",
        lambda config, cluster, *, role, **kwargs: _FakeServer(role),
    )
    served = parse_rollout_config(
        _config(
            models={
                "policy": {"deployment": "nvflow", "model": "/models/policy", "num_gpus": 4},
                "judge": {"deployment": "nvflow", "model": "/models/judge", "num_gpus": 4},
            }
        )
    )
    hosted = parse_rollout_config(_config())

    served_command = "\n".join(_rendered_commands(build_rollout_jobs(served, {}, "native")[0]))
    hosted_command = "\n".join(_rendered_commands(build_rollout_jobs(hosted, {}, "native")[0]))

    assert 'if nvflow_server_up "$NVFLOW_POLICY_URL"; then policy_misses=0;' in served_command
    assert 'nvflow_judge_in_use 0 && nvflow_server_up "$NVFLOW_JUDGE_URL" && return 0' in (
        served_command
    )
    assert "nvflow_watch_servers" not in hosted_command


def test_without_judge_servers_each_chunk_gets_a_job_and_a_judge_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _label_servers(monkeypatch)
    jobs = build_rollout_jobs(_shared_judges(num_chunks=2, dependent_jobs=0), {}, "native")

    assert [job["name"] for job in jobs] == [
        "native-job-0-collect-rollouts-group-0-attempt-0",
        "native-job-0-collect-rollouts-group-1-attempt-0",
        "native-job-1-analyze-rollouts",
    ]
    label = "job-0-collect-rollouts-group-0-attempt-0"
    groups = _groups(jobs[0])
    assert [group.name for group in groups] == [f"{label}-chunk-0-policy", f"{label}-judge-0"]
    client = _inline(groups[0].commands[1])
    assert "+judge_model.responses_api_models.vllm_model.route_around_failing_endpoints=true" in (
        client
    )
    assert f".vllm_exit_judge_{label}-judge-0_" in client
    # One judge needs no choice at startup, and one chunk waits for no other.
    assert "nvflow_choose_judges" not in client
    assert "_ended_" not in client


_SERVED_MODELS: dict[str, Any] = {
    "policy": {
        "deployment": "nvflow",
        "model": "/models/policy",
        "num_gpus": 4,
        "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 4}},
    },
    "judge": {
        "deployment": "nvflow",
        "model": "/models/judge",
        "num_gpus": 2,
        "gym_model": {"vllm_serve_kwargs": {"tensor_parallel_size": 2}},
    },
}


def _shared_judges(**rollout: Any) -> native_rollout.RolloutConfig:
    return parse_rollout_config(_config(models=deepcopy(_SERVED_MODELS), **rollout))


class _LabeledServer(_FakeServer):
    """A fake server whose host names the job label its port file carries."""

    def __init__(self, role: str, job_label: str) -> None:
        super().__init__(role)
        self.job_label = job_label

    def hostname_ref(self) -> str:
        return f"{self.job_label}-host"


def _label_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        native_rollout,
        "make_server_script",
        lambda config, cluster, *, role, job_label, **kwargs: _LabeledServer(role, job_label),
    )


def _inline(command: Any) -> str:
    inline = command.script.inline
    return inline() if callable(inline) else str(inline)


@pytest.mark.parametrize(
    "judge",
    [
        None,
        {"deployment": "external", "model": "judge", "base_url": "https://judge.example/v1"},
        {
            "deployment": "gym",
            "model": "/models/judge",
            "num_gpus": 2,
            "gym_model": {
                "return_token_id_information": False,
                "uses_reasoning_parser": False,
                "vllm_serve_env_vars": {"VLLM_RAY_DP_PACK_STRATEGY": "strict"},
                "vllm_serve_kwargs": {
                    "data_parallel_size": 1,
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
            },
        },
    ],
    ids=["no-judge", "hosted", "gym-deployed"],
)
def test_judge_servers_is_ignored_without_a_judge_nvflow_serves(
    judge: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    models: dict[str, Any] = {"policy": deepcopy(_SERVED_MODELS["policy"])}
    if judge is not None:
        models["judge"] = judge
    details: list[tuple[str, str]] = []
    monkeypatch.setattr(
        native_rollout.console, "detail", lambda label, value: details.append((label, str(value)))
    )
    _label_servers(monkeypatch)

    params = parse_rollout_config(
        _config(models=models, num_chunks=2, dependent_jobs=0, judge_servers=1)
    )
    jobs = native_rollout.rollout_operation(params, "local", "native")

    assert [job["name"] for job in jobs] == [
        "native-job-0-collect-rollouts-chunk-0-attempt-0",
        "native-job-0-collect-rollouts-chunk-1-attempt-0",
        "native-job-1-analyze-rollouts",
    ]
    assert ("Judges", "judge_servers ignored: NVFlow serves no judge here") in details


@pytest.mark.parametrize("value", [0, -1, True, "2", 1.5])
def test_judge_servers_is_a_positive_integer(value: object) -> None:
    with pytest.raises(NativeRolloutConfigError, match="judge_servers' must be a positive integer"):
        _shared_judges(judge_servers=value)


def test_sharing_judges_keeps_the_rollouts_fingerprints() -> None:
    alone = _shared_judges(num_chunks=4)
    shared = _shared_judges(num_chunks=4, judge_servers=2)

    assert (alone.judge_servers, shared.judge_servers) == (None, 2)
    assert native_rollout._rollout_checks(alone) == native_rollout._rollout_checks(shared)
    assert native_rollout._nvflow_settings_sha256(alone) == native_rollout._nvflow_settings_sha256(
        shared
    )


@pytest.mark.parametrize(
    ("chunks", "judges", "expected"),
    [
        (5, 2, [((0, 1, 2), 1), ((3, 4), 1)]),
        (10, 2, [((0, 1, 2, 3, 4), 1), ((5, 6, 7, 8, 9), 1)]),
        (24, 6, [(tuple(range(start, start + 4)), 1) for start in range(0, 24, 4)]),
        (2, 4, [((0,), 2), ((1,), 2)]),
        (3, 5, [((0,), 2), ((1,), 2), ((2,), 1)]),
    ],
)
def test_chunks_share_their_judges_in_the_fewer_of_k_and_n_jobs(
    chunks: int, judges: int, expected: list[tuple[tuple[int, ...], int]]
) -> None:
    params = _shared_judges(num_chunks=chunks, judge_servers=judges)

    groups = native_rollout._rollout_groups(params, list(range(chunks)))

    assert [(group.chunks, group.judges) for group in groups] == expected


@pytest.mark.parametrize(
    ("left", "expected"),
    [
        ([1, 5, 6, 9], [((1, 5, 6, 9), 1)]),
        (list(range(8, 16)), [((8, 9, 10, 11), 1), ((12, 13, 14, 15), 1)]),
        ([], []),
    ],
)
def test_a_relaunch_scales_the_judges_with_the_chunks_left(
    left: list[int], expected: list[tuple[tuple[int, ...], int]]
) -> None:
    params = _shared_judges(num_chunks=24, judge_servers=6)

    groups = native_rollout._rollout_groups(params, left)

    assert [(group.chunks, group.judges) for group in groups] == expected


def test_chunks_that_share_a_judge_run_in_one_job_with_their_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _label_servers(monkeypatch)
    jobs = build_rollout_jobs(
        _shared_judges(num_chunks=5, judge_servers=2), {}, "native", ["prepare-exp"]
    )

    assert [job["name"] for job in jobs] == [
        "native-job-0-collect-rollouts-group-0-attempt-0",
        "native-job-0-collect-rollouts-group-0-attempt-1",
        "native-job-0-collect-rollouts-group-1-attempt-0",
        "native-job-0-collect-rollouts-group-1-attempt-1",
        "native-job-1-analyze-rollouts",
    ]
    assert jobs[0]["dependencies"] == ["prepare-exp"]
    assert jobs[1]["dependencies"] == [jobs[0]]
    assert jobs[4]["dependencies"] == [jobs[1], jobs[3]]
    label = "job-0-collect-rollouts-group-0-attempt-0"
    first = _groups(jobs[0])
    assert [group.name for group in first] == [
        f"{label}-chunk-0-policy",
        f"{label}-chunk-1-policy",
        f"{label}-chunk-2-policy",
        f"{label}-judge-0",
    ]
    assert [group.hardware.num_gpus for group in first] == [4, 4, 4, 2]
    assert [[command.name for command in group.commands] for group in first][:2] == [
        [f"{label}-chunk-0-policy", f"{label}-chunk-0-client"],
        [f"{label}-chunk-1-policy", f"{label}-chunk-1-client"],
    ]
    assert {group.log_dir for group in first} == {
        "/outputs/collect/finance/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs"
    }
    assert all(
        group.hardware.sbatch_kwargs["dependency_type"] == "afterany" for group in _groups(jobs[1])
    )


def test_each_client_reaches_its_own_policy_and_its_jobs_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _label_servers(monkeypatch)
    [first, *_rest] = build_rollout_jobs(
        _shared_judges(num_chunks=3, judge_servers=1, dependent_jobs=0), {}, "native"
    )
    label = "job-0-collect-rollouts-group-0-attempt-0"
    groups = _groups(first)
    client = _inline(groups[1].commands[1])
    policy = _inline(groups[1].commands[0])
    judge = _inline(groups[3].commands[0])

    assert f'POLICY_HOST="{label}-chunk-1-host"' in client
    assert f'JUDGE_HOST="{label}-judge-0-host"' in client
    assert f".vllm_port_policy_{label}-chunk-1_" in client
    assert f".vllm_port_judge_{label}-judge-0_" in client
    assert '"+judge_model.responses_api_models.vllm_model.base_url=${NVFLOW_JUDGE_URL}"' in client
    # The same on every launch, so a relaunch that regroups the chunks can resume them.
    assert (
        "+judge_model.responses_api_models.vllm_model.route_around_failing_endpoints=true" in client
    )
    # With one judge, a call keeps retrying it, as without route-around.
    assert "+judge_model.responses_api_models.vllm_model.endpoint_connection_retries=null" in client
    assert "nvflow_choose_judges" not in client
    # The client watches its own policy's and the judge's exit files.
    assert f".vllm_exit_policy_{label}-chunk-1_" in client
    assert f".vllm_exit_judge_{label}-judge-0_" in client
    # The client of a chunk that has ended waits for the other two before it exits.
    assert ".chunk_0_ended_" in client and ".chunk_2_ended_" in client
    # A finished chunk's policy keeps its step; the judge stops once every chunk is done.
    assert "policy server idles until the job ends" in policy
    assert judge.count("chunks/chunk-") > policy.count("chunks/chunk-")
    # Each server records its exit and keeps its step, so the job carries on.
    assert f".vllm_exit_policy_{label}-chunk-1_" in policy
    assert "Chunk 1's policy exited with status" in policy
    assert f".vllm_exit_judge_{label}-judge-0_" in judge
    assert "Judge 0 exited with status" in judge


def test_a_chunk_with_several_judges_spreads_its_rollouts_across_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _label_servers(monkeypatch)
    [first, second, _analysis] = build_rollout_jobs(
        _shared_judges(num_chunks=2, judge_servers=4, dependent_jobs=0), {}, "native"
    )
    label = "job-0-collect-rollouts-group-0-attempt-0"
    groups = _groups(first)
    client = _inline(groups[0].commands[1])

    assert [group.name for group in groups] == [
        f"{label}-chunk-0-policy",
        f"{label}-judge-0",
        f"{label}-judge-1",
    ]
    assert len(_groups(second)) == 3
    assert f'JUDGE_0_HOST="{label}-judge-0-host"' in client
    assert f'JUDGE_1_HOST="{label}-judge-1-host"' in client
    assert 'NVFLOW_JUDGE_URLS="[$NVFLOW_JUDGE_0_URL,$NVFLOW_JUDGE_1_URL]"' in client
    assert '"+judge_model.responses_api_models.vllm_model.base_url=${NVFLOW_JUDGE_URLS}"' in client
    assert "+judge_model.responses_api_models.vllm_model.route_around_failing_endpoints=true" in (
        client
    )
    assert "endpoint_connection_retries" not in client
    for index in (0, 1):
        assert (
            f'nvflow_judge_in_use {index} && nvflow_server_up "$NVFLOW_JUDGE_{index}_URL" && return 0'
            in client
        )
    # Gym starts with the judges that answered, waiting for the first as long as for any model.
    assert "nvflow_choose_judges" in client
    assert "[ $((SECONDS - started)) -lt 3600 ]" in client
    assert "_ended_" not in client
    assert "Judge 0 exited with status" in _inline(groups[1].commands[0])
    assert "idles until the job ends" not in _inline(groups[0].commands[0])

    config = _config(models=deepcopy(_SERVED_MODELS), num_chunks=2, judge_servers=4)
    config["environments"]["finance"]["gym"] = {"model_endpoint_readiness_timeout_seconds": 7200}
    [first, *_] = build_rollout_jobs(parse_rollout_config(config), {}, "native")
    assert "[ $((SECONDS - started)) -lt 7200 ]" in _inline(_groups(first)[0].commands[1])


def test_a_judge_setting_for_route_around_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    _label_servers(monkeypatch)
    models = deepcopy(_SERVED_MODELS)
    models["judge"]["gym_model"]["route_around_failing_endpoints"] = False
    params = parse_rollout_config(
        _config(models=models, num_chunks=1, judge_servers=2, dependent_jobs=0)
    )

    client = _inline(_groups(build_rollout_jobs(params, {}, "native")[0])[0].commands[1])

    assert "vllm_model.route_around_failing_endpoints=false" in client
    assert "route_around_failing_endpoints=true" not in client


def test_a_relaunch_runs_only_the_chunks_left(monkeypatch: pytest.MonkeyPatch) -> None:
    _label_servers(monkeypatch)
    params = _shared_judges(num_chunks=6, judge_servers=2, dependent_jobs=0)

    jobs = build_rollout_jobs(params, {}, "native", completed_chunks=frozenset({0, 1, 2, 4}))

    [collect] = [job for job in jobs if job["role"] == "collect-rollouts"]
    assert [group.name.split("attempt-0-")[1] for group in _groups(collect)] == [
        "chunk-3-policy",
        "chunk-5-policy",
        "judge-0",
    ]


def _wait_for_the_other_chunk(script: str, markers: Path, env: dict[str, str]) -> int:
    """Run a client of chunk 0 of a job with chunk 1, and return its status once chunk 1 ends."""
    import time

    process = subprocess.Popen(
        ["bash", "-c", script],
        env={**os.environ, "SLURM_JOB_ID": "7", **env},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while not (markers / ".chunk_0_ended_7_0").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(0.5)
        assert process.poll() is None
        (markers / ".chunk_1_ended_7_0").touch()
        return process.wait(timeout=30)
    finally:
        process.kill()


@pytest.mark.parametrize(
    "status", [0, _CHUNK_STOPPED, 3], ids=["done", "policy-gone", "client-failed"]
)
def test_a_client_whose_chunk_ended_waits_for_the_other_chunks_of_its_job(
    tmp_path: Path, status: int
) -> None:
    script = native_rollout._finish_together(
        f"exit {status}", 0, (0, 1), str(tmp_path), poll_seconds=0.1
    )

    assert _wait_for_the_other_chunk(script, tmp_path, {}) == status


def test_a_chunk_whose_policy_stops_answering_waits_while_the_others_run(tmp_path: Path) -> None:
    watched, down, _attempts = _watched_script(
        tmp_path, 'sleep 0.5; touch "$DOWN/policy"; exec sleep 30', 1, shared=True
    )
    script = native_rollout._finish_together(watched, 0, (0, 1), str(tmp_path), poll_seconds=0.1)

    assert _wait_for_the_other_chunk(script, tmp_path, {"DOWN": str(down)}) == _CHUNK_STOPPED


def test_a_chunk_whose_gym_never_starts_waits_while_the_others_run(tmp_path: Path) -> None:
    # As when Gym gives up on a policy that never answers, on every startup attempt.
    watched, down, attempts = _watched_script(tmp_path, "exit 1", 1, shared=True)
    script = native_rollout._finish_together(watched, 0, (0, 1), str(tmp_path), poll_seconds=0.1)

    env = {"DOWN": str(down), "NVFLOW_GYM_RETRY_DELAY": "0"}
    assert _wait_for_the_other_chunk(script, tmp_path, env) == 1
    assert attempts.read_text().strip() == str(native_rollout.GYM_STARTUP_ATTEMPTS)


@pytest.mark.parametrize("status", [75, 76], ids=["incomplete-evaluation", "no-retry-helps"])
def test_gyms_own_exit_statuses_end_only_the_chunk(tmp_path: Path, status: int) -> None:
    # Gym exits 75 for an evaluation it could not finish and 76 when another attempt
    # cannot help; neither means the job's judges are gone.
    script = native_rollout._finish_together(
        f"exit {status}", 0, (0, 1), str(tmp_path), poll_seconds=0.1
    )

    assert _wait_for_the_other_chunk(script, tmp_path, {}) == status


@pytest.mark.parametrize(
    ("client", "engine", "status"),
    [(f"exit {_SERVERS_DOWN}", "", _SERVERS_DOWN), ("exit 130", "", 130), ("exit 3", "ray", 3)],
    ids=["judges-gone", "ctrl-c", "ray"],
)
def test_a_client_ends_without_waiting_when_its_judges_are_gone_or_it_runs_on_ray(
    tmp_path: Path, client: str, engine: str, status: int
) -> None:
    script = native_rollout._finish_together(client, 0, (0, 1), str(tmp_path), poll_seconds=0.1)

    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_ENGINE": engine},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == status
    assert not list(tmp_path.iterdir())


def test_a_server_that_exits_records_it_and_keeps_its_step_on_slurm_only(tmp_path: Path) -> None:
    import signal
    import time

    from nvflow.integrations.nemo_gym.job_scripts import make_server_script, server_exit_file

    # NVFlow's real server script; outside a container its server command fails at once.
    server = make_server_script(
        {"model_path": "/models/judge", "num_gpus": 2},
        {"executor": "slurm", "containers": {"vllm": "image"}, "mounts": ["/models:/models"]},
        role="judge",
        log_dir=str(tmp_path),
        job_label="lbl",
    )
    native_rollout._stay_up(server, server_exit_file(str(tmp_path), "judge", "lbl"), "Judge 1")
    clean = {key: value for key, value in os.environ.items() if key != "NVFLOW_ENGINE"}
    env = {**clean, "SLURM_JOB_ID": "7"}
    on_ray = subprocess.run(
        ["bash", "-c", server.inline],
        env={**env, "NVFLOW_ENGINE": "ray"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    exit_file = tmp_path / ".vllm_exit_judge_lbl_7_0.txt"
    assert on_ray.returncode != 0 and exit_file.exists()
    exit_file.unlink()
    log = tmp_path / "judge.log"
    with log.open("w") as stderr:
        on_slurm = subprocess.Popen(
            ["bash", "-c", server.inline],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 30
        while not exit_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(0.5)
        assert on_slurm.poll() is None
    finally:
        # Slurm ends the whole step, its idle sleep included.
        os.killpg(on_slurm.pid, signal.SIGKILL)
        on_slurm.wait(timeout=30)

    assert exit_file.exists()
    assert "Judge 1 exited with status" in log.read_text()


def test_a_server_clears_an_earlier_runs_exit_file_before_it_starts(tmp_path: Path) -> None:
    exit_file = tmp_path / ".vllm_exit_judge_lbl__0.txt"
    exit_file.touch()
    server = _FakeServer("judge")
    server.set_inline(f'[ -e "{exit_file}" ] && echo stale || echo fresh; (exit 3)')
    native_rollout._stay_up(server, str(exit_file), "Judge 0")

    result = subprocess.run(
        ["bash", "-c", server.inline],
        env={**os.environ, "NVFLOW_ENGINE": "ray"},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.stdout.strip() == "fresh"
    assert result.returncode == 3
    assert exit_file.exists()


def _choose(
    tmp_path: Path, silent: tuple[str, ...], exited: tuple[str, ...] = ()
) -> tuple[subprocess.CompletedProcess[str], float]:
    import time

    down = tmp_path / "down"
    down.mkdir()
    for host in silent:
        (down / host).touch()
    for host in exited:
        (down / f"{host}.exited").touch()
    urls = ["$NVFLOW_JUDGE_0_URL", "$NVFLOW_JUDGE_1_URL"]
    script = (
        "set -euo pipefail\n"
        + _CURL_FAKE
        + "NVFLOW_JUDGE_0_URL=http://judge0:8000/v1 NVFLOW_JUDGE_1_URL=http://judge1:8000/v1\n"
        + native_rollout._server_watcher(None, urls)
        + "\n"
        + native_rollout._choose_judges(
            # bash counts whole seconds, so each wait may end up to a second early.
            urls,
            [f"{down}/judge0.exited", f"{down}/judge1.exited"],
            grace=2,
            limit=3,
            poll=0.1,
        )
        + '\necho "judges=$NVFLOW_JUDGE_URLS;$NVFLOW_JUDGES_IN_USE"\n'
    )
    started = time.monotonic()
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "DOWN": str(down)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result, time.monotonic() - started


@pytest.mark.parametrize(
    ("silent", "exited", "judges", "watched", "waits"),
    [
        ((), (), "[http://judge0:8000/v1,http://judge1:8000/v1]", "0 1", False),
        (("judge1",), (), "[http://judge0:8000/v1]", "0", True),
        (("judge1",), ("judge1",), "[http://judge0:8000/v1]", "0", False),
    ],
    ids=["both-answer", "one-silent", "one-exited"],
)
def test_gym_starts_with_the_judges_that_answered(
    tmp_path: Path,
    silent: tuple[str, ...],
    exited: tuple[str, ...],
    judges: str,
    watched: str,
    waits: bool,
) -> None:
    result, elapsed = _choose(tmp_path, silent, exited)

    assert result.returncode == 0
    gym_judges, watched_judges = result.stdout.strip().split(";")
    assert (gym_judges, watched_judges.split()) == (f"judges={judges}", watched.split())
    # A silent judge gets the grace period; an exited one doesn't.
    assert (elapsed >= 1) == waits


def test_a_judge_left_out_at_startup_does_not_keep_the_job_going(tmp_path: Path) -> None:
    # Gym starts with judge0 alone; judge1 answering later doesn't count once judge0 exits.
    status, _attempts, stderr = _run_watched(
        tmp_path,
        'rm "$DOWN/judge1"; touch "$DOWN/judge0.exited"; exec sleep 30',
        2,
        ("judge1",),
        shared=True,
        choose=True,
    )

    assert status == _SERVERS_DOWN
    assert "every judge exited; ending the job" in stderr


@pytest.mark.parametrize(
    ("exited", "waits"), [((), True), (("judge0", "judge1"), False)], ids=["silent", "exited"]
)
def test_a_job_whose_judges_never_answer_ends(
    tmp_path: Path, exited: tuple[str, ...], waits: bool
) -> None:
    result, elapsed = _choose(tmp_path, ("judge0", "judge1"), exited)

    assert result.returncode == _SERVERS_DOWN
    assert "No judge answered" in result.stderr
    assert (elapsed >= 2) == waits
    assert elapsed < 10


def _start_aggregate_environment(tmp_path: Path, start: str) -> tuple[int, int, str]:
    from pathlib import PurePosixPath

    from nvflow.integrations.nemo_gym.shell_snippets import SHELL_STOP_BACKGROUND_PROCESS

    attempts = tmp_path / "attempts"
    command = "bash -c " + shlex.quote(
        f"n=$(( $(cat {attempts} 2>/dev/null || echo 0) + 1 )); echo $n > {attempts}; {start}"
    )
    log = PurePosixPath((tmp_path / "environment.log").as_posix())
    script = (
        "set -euo pipefail\nfind_free_port() { echo 12345; }\n"
        + SHELL_STOP_BACKGROUND_PROCESS
        + native_rollout._start_aggregate_environment(command, log)
        + '\nkill -9 "$aggregate_env_pid"\ntrap - EXIT'
    )
    result = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "NVFLOW_GYM_RETRY_DELAY": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.returncode, int(attempts.read_text()), result.stderr


def test_an_aggregation_environment_that_exits_during_startup_is_started_again(
    tmp_path: Path,
) -> None:
    status, attempts, stderr = _start_aggregate_environment(
        tmp_path, "[ $n -ge 3 ] || exit 4; echo 'All 2 / 2 servers ready!'; exec sleep 30"
    )

    assert (status, attempts) == (0, 3)
    assert "starting it again (attempt 3 of 3)" in stderr


def test_aggregation_startup_gives_up_after_three_attempts(tmp_path: Path) -> None:
    status, attempts, stderr = _start_aggregate_environment(tmp_path, "exit 4")

    assert (status, attempts) == (1, 3)
    assert "exited during startup" in stderr
