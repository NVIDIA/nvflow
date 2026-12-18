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
"""Thin NVFlow control plane for native NeMo Gym rollout collection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from nemo_skills.pipeline.utils.scripts import BaseJobScript, ServerScript

from nvflow.core import console
from nvflow.execution.filesystem import TargetFilesystem
from nvflow.integrations.model_servers.health import (
    HEALTH_CHECK_CURL,
    HEALTH_CHECK_INTERVAL_SECONDS,
    HEALTH_CHECK_STARTUP_POLL_SECONDS,
    JUDGE_STARTUP_GRACE_SECONDS,
    JUDGE_STARTUP_LIMIT_SECONDS,
    MISSED_HEALTH_CHECKS,
)
from nvflow.integrations.nemo_skills.filesystem import CONTAINER_CODE_DIR
from nvflow.integrations.nemo_skills.slurm import (
    dependency_sbatch_kwargs,
    parse_extra_sbatch_args,
)

from .contracts import (
    ModelEndpoint,
    NativeRolloutConfigError,
    RewardConfig,
    RolloutConfig,
    result_gym_overrides,
)
from .job_scripts import (
    ServerAddress,
    _read_server_addresses,
    make_bash_script,
    make_server_script,
    server_exit_file,
)
from .native_commands import (
    ArgumentValue,
    OverrideValue,
    hydra_expression,
    render_gym_command,
    shell_variable,
)
from .native_contract import (
    NATIVE_GYM_SOURCE_ROOT,
    NativeGymArtifactPaths,
    run_manifest_path_for,
)
from .operation_config import parse_model_endpoint, parse_rollout_config
from .postprocess import (
    build_blade_script,
    build_dataset_selection_cleanup,
    build_dataset_selection_cmd,
)
from .runtime_binding import render_runtime_binding_command
from .shell_snippets import SHELL_FIND_FREE_PORT, SHELL_STOP_BACKGROUND_PROCESS

_SHARD_MODULE = "nvflow.integrations.nemo_gym.native_sharding"
_NVFLOW_METRICS_MODULE = "nvflow.integrations.nemo_gym.workers.nvflow_metrics"


def _hydra_collection(value: object, path: str) -> str:
    if isinstance(value, Mapping):
        entries = []
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise NativeRolloutConfigError(f"{path!r} contains an invalid key")
            entries.append(f"{key}:{_hydra_collection(item, f'{path}.{key}')}")
        return "{" + ",".join(entries) + "}"
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return "[" + ",".join(_hydra_collection(item, path) for item in value) + "]"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, int | float):
        return str(value)
    raise NativeRolloutConfigError(
        f"Gym override {path!r} has unsupported value {type(value).__name__}"
    )


def _flatten(prefix: str, value: Mapping[str, Any]) -> dict[str, OverrideValue]:
    flattened: dict[str, OverrideValue] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise NativeRolloutConfigError(f"{prefix!r} contains an invalid key")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, Mapping):
            if item:
                flattened.update(_flatten(path, item))
            else:
                flattened[path] = hydra_expression("{}")
        elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
            flattened[path] = hydra_expression(_hydra_collection(item, path))
        elif item is None or isinstance(item, str | int | float | bool):
            flattened[path] = item
        else:
            raise NativeRolloutConfigError(
                f"Gym override {path!r} has unsupported value {type(item).__name__}"
            )
    return flattened


def _api_key(endpoint: ModelEndpoint) -> OverrideValue:
    return shell_variable(endpoint.api_key_env) if endpoint.api_key_env else "EMPTY"


def _gym_model_config(endpoint: ModelEndpoint) -> dict[str, Any]:
    """Return Gym-native fields, excluding NVFlow server-launch settings."""
    config = dict(endpoint.gym_model)
    if not endpoint.gym_deployed:
        config.pop("vllm_serve_kwargs", None)
        config.pop("vllm_serve_env_vars", None)
        config.pop("show_vllm_engine_stats", None)
        config.pop("debug", None)
    return config


def _model_overrides(
    params: RolloutConfig,
    policy_url: OverrideValue | None,
    judge_url: OverrideValue | None,
    *,
    route_around: bool = False,
    judges: int = 1,
) -> dict[str, OverrideValue]:
    policy = params.policy
    overrides: dict[str, OverrideValue] = {
        "head_server.host": "127.0.0.1",
        "head_server.port": shell_variable("NVFLOW_ROLLOUT_HEAD_PORT"),
        "policy_model_name": policy.model,
        "skip_venv_if_present": True,
        "reuse_existing_data_preparation": True,
        "num_repeats_add_seed": True,
        "route_failures_to_sidecar": True,
        "upload_rollouts": False,
    }
    if policy_url is not None:
        overrides["policy_base_url"] = policy_url
        overrides["policy_api_key"] = _api_key(policy)
    prefix = f"policy_model.responses_api_models.{policy.model_type}"
    overrides.update(_flatten(prefix, _gym_model_config(policy)))
    overrides.update(_flatten("", params.gym_overrides))

    judge = params.judge
    if judge is None:
        return overrides
    judge_type = judge.model_type
    assert judge_type is not None
    prefix = f"judge_model.responses_api_models.{judge_type}"
    overrides[f"{prefix}.entrypoint"] = "app.py"
    if judge_type == "openai_model":
        overrides[f"{prefix}.openai_model"] = judge.model
        overrides[f"{prefix}.openai_base_url"] = judge_url
        overrides[f"{prefix}.openai_api_key"] = _api_key(judge)
    else:
        overrides[f"{prefix}.model"] = judge.model
        if judge_type != "local_vllm_model":
            overrides[f"{prefix}.base_url"] = judge_url
            overrides[f"{prefix}.api_key"] = _api_key(judge)
    overrides.update(_flatten(prefix, _gym_model_config(judge)))
    if route_around:
        # Moves a dead judge's sessions to the others; unset, they retry it without limit.
        overrides.setdefault(f"{prefix}.route_around_failing_endpoints", True)
        if judges == 1:
            # Route-around bounds a call's connection retries. With no judge to move to, a call that
            # gave up would be kept as a judge failure that no follow-up job grades again.
            overrides.setdefault(f"{prefix}.endpoint_connection_retries", None)
    return overrides


def _shard_artifacts(params: RolloutConfig, chunk_index: int) -> NativeGymArtifactPaths:
    return params.layout.chunk_artifacts(chunk_index)


def _shard_manifest(params: RolloutConfig, chunk_index: int) -> PurePosixPath:
    return params.layout.chunk_manifest(chunk_index)


def _root_artifacts(params: RolloutConfig) -> NativeGymArtifactPaths:
    return params.layout.analyzed_artifacts


def _analyzed_completion_artifacts(
    params: RolloutConfig,
    artifacts: NativeGymArtifactPaths,
) -> dict[str, PurePosixPath]:
    assert artifacts == params.layout.analyzed_artifacts
    return params.layout.analyzed_completion_artifacts(
        include_profiles=params.num_repeats >= 2,
        include_evaluation=params.report_module is not None,
        include_blade=params.blade_command is not None,
    )


def _rollout_payload(params: RolloutConfig) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input_data": params.input_data,
        "client_container": params.client_container,
        "vllm_container": (
            params.vllm_container
            if params.policy.uses_workflow_vllm_container
            or (params.judge is not None and params.judge.uses_workflow_vllm_container)
            else None
        ),
        "installation_command": params.installation_command,
        "config_paths": list(params.config_paths),
        "agent_name": params.agent_name,
        "num_repeats": params.num_repeats,
        "num_chunks": params.num_chunks,
        "max_num_samples": params.max_num_samples,
        "responses_create_params": params.responses_create_params,
    }
    if params.allow_empty_input:
        payload["allow_empty_input"] = True
    return payload


def _sha256_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _rollout_config_sha256(params: RolloutConfig) -> str:
    """Fingerprint every setting that can change collected rollout semantics.

    How many rollouts run at once, follow-up jobs, how the servers are sized and
    placed, and how long Gym waits for them are left out, so a resumed run may
    change them.
    """
    return _sha256_json(
        {
            **_rollout_payload(params),
            "schema_version": 2,
            "gym_overrides": result_gym_overrides(params.gym_overrides),
            "policy": params.policy.behavior(),
            "judge": params.judge.behavior() if params.judge is not None else None,
        }
    )


def _nvflow_settings_sha256(params: RolloutConfig) -> str:
    """Fingerprint the settings NVFlow owns: the rollout fingerprint without Gym overrides.

    A resumed chunk whose settings differ only in Gym overrides is left to Gym's own
    resume check, when the Gym that wrote its rollouts has one.
    """
    return _sha256_json(
        {
            **_rollout_payload(params),
            "kind": "nvflow_rollout_settings",
            "schema_version": 1,
            "policy": params.policy.behavior(),
            "judge": params.judge.behavior() if params.judge is not None else None,
        }
    )


def _legacy_rollout_config_sha256(params: RolloutConfig) -> str:
    """Fingerprint the settings the way runs started before resizing on resume recorded them."""
    return _sha256_json(
        {
            **_rollout_payload(params),
            "schema_version": 1,
            "dependent_jobs": params.dependent_jobs,
            "concurrency": params.concurrency,
            "gym_overrides": params.gym_overrides,
            "policy": params.policy.legacy_behavior(),
            "judge": params.judge.legacy_behavior() if params.judge is not None else None,
        }
    )


def _rollout_checks(params: RolloutConfig) -> dict[str, Any]:
    """Return the fingerprints a chunk's evidence must carry.

    Evidence from a run started before resizing on resume carries the legacy
    fingerprint, which stays accepted while that run's settings are unchanged.
    """
    current = _rollout_config_sha256(params)
    legacy = (_legacy_rollout_config_sha256(params),)
    return {
        "behavior_sha256": current,
        "accepted_behavior_sha256": legacy,
        "manifest_behavior_sha256": current,
        "accepted_manifest_behavior_sha256": legacy,
    }


def _analysis_checks(params: RolloutConfig) -> dict[str, Any]:
    """Return the fingerprints the analyzed root's evidence must carry."""
    legacy_rollout = _legacy_rollout_config_sha256(params)
    return {
        "behavior_sha256": _analysis_config_sha256(params),
        "accepted_behavior_sha256": (_analysis_config_sha256(params, legacy_rollout),),
        "manifest_behavior_sha256": _rollout_config_sha256(params),
        "accepted_manifest_behavior_sha256": (legacy_rollout,),
    }


def _analysis_config_sha256(params: RolloutConfig, rollout_sha256: str | None = None) -> str:
    payload = {
        "kind": "rollout_analysis",
        "schema_version": 1,
        "rollout_sha256": rollout_sha256 or _rollout_config_sha256(params),
        "enrich_module": params.enrich_module,
        "report_module": params.report_module,
        "blade_command": params.blade_command,
    }
    if params.report_options:
        payload["report_options"] = params.report_options
    return hashlib.sha256(
        json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    ).hexdigest()


def _managed_model_paths(params: RolloutConfig) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            endpoint.model
            for endpoint in (params.policy, params.judge)
            if endpoint is not None
            and endpoint.deployment in {"gym", "nvflow"}
            and endpoint.model is not None
            and PurePosixPath(endpoint.model).is_absolute()
        )
    )


def _completed_chunks(
    params: RolloutConfig,
    filesystem: TargetFilesystem,
) -> frozenset[int]:
    """Return only chunks whose content-hashed completion evidence validates."""
    validate = getattr(filesystem, "batch_completion_matches", None)
    if not callable(validate):
        return frozenset()
    artifacts = [_shard_artifacts(params, index) for index in range(params.num_chunks)]
    checks = _rollout_checks(params)
    matches = validate(
        [
            {
                "materialized_inputs": artifact.materialized_inputs.as_posix(),
                "successes": artifact.rollouts.as_posix(),
                "marker": artifact.completion.as_posix(),
                "behavior_sha256": checks["behavior_sha256"],
                "accepted_behavior_sha256": list(checks["accepted_behavior_sha256"]),
                "behavior_manifest": None,
                "reference_completion": None,
                "source": params.input_data,
                "shard_manifest": _shard_manifest(params, index).as_posix(),
                "manifest_behavior_sha256": checks["manifest_behavior_sha256"],
                "accepted_manifest_behavior_sha256": list(
                    checks["accepted_manifest_behavior_sha256"]
                ),
            }
            for index, artifact in enumerate(artifacts)
        ]
    )
    return frozenset(index for index, matched in enumerate(matches) if matched)


def _worker(*args: object) -> str:
    argv = [
        "python3",
        "-m",
        _SHARD_MODULE,
        *(os.fspath(arg) if isinstance(arg, os.PathLike) else str(arg) for arg in args),
    ]
    return f'PYTHONPATH="{CONTAINER_CODE_DIR}${{PYTHONPATH:+:$PYTHONPATH}}" ' + shlex.join(argv)


def _reject_legacy_layout(params: RolloutConfig | RewardConfig) -> str:
    checks = " || ".join(
        f"[ -e {shlex.quote(path.as_posix())} ]" for path in params.layout.legacy_paths
    )
    return (
        f"if {checks}; then\n"
        f'  echo "ERROR: legacy flat Gym artifacts exist under {params.output_dir}; '
        'use a fresh output root for the job-oriented layout" >&2\n'
        "  exit 1\n"
        "fi"
    )


def _completion_arguments(
    action: str,
    artifacts: NativeGymArtifactPaths,
    behavior_sha256: str | None,
    accepted_behavior_sha256: Sequence[str],
    shard_manifests: Sequence[PurePosixPath],
    completion_artifacts: Mapping[str, PurePosixPath] | None,
    manifest_source: str | None,
    manifest_behavior_sha256: str | None,
    accepted_manifest_behavior_sha256: Sequence[str],
) -> list[object]:
    arguments: list[object] = [
        action,
        "--materialized-inputs",
        artifacts.materialized_inputs,
        "--successes",
        artifacts.rollouts,
        "--completion",
        artifacts.completion,
    ]
    if behavior_sha256 is not None:
        arguments.extend(("--behavior-sha256", behavior_sha256))
        if action == "validate":
            for accepted in accepted_behavior_sha256:
                arguments.extend(("--accept-behavior-sha256", accepted))
    for manifest in shard_manifests:
        arguments.extend(("--shard-manifest", manifest))
    if shard_manifests and manifest_source is not None:
        arguments.extend(("--source", manifest_source))
    if shard_manifests and manifest_behavior_sha256 is not None:
        arguments.extend(("--manifest-behavior-sha256", manifest_behavior_sha256))
        for accepted in accepted_manifest_behavior_sha256:
            arguments.extend(("--accept-manifest-behavior-sha256", accepted))
    for name, path in sorted((completion_artifacts or {}).items()):
        arguments.extend(("--artifact", f"{name}={path}"))
    return arguments


def _validate(
    artifacts: NativeGymArtifactPaths,
    behavior_sha256: str | None = None,
    shard_manifests: Sequence[PurePosixPath] = (),
    completion_artifacts: Mapping[str, PurePosixPath] | None = None,
    manifest_source: str | None = None,
    manifest_behavior_sha256: str | None = None,
    accepted_behavior_sha256: Sequence[str] = (),
    accepted_manifest_behavior_sha256: Sequence[str] = (),
) -> str:
    return _worker(
        *_completion_arguments(
            "validate",
            artifacts,
            behavior_sha256,
            accepted_behavior_sha256,
            shard_manifests,
            completion_artifacts,
            manifest_source,
            manifest_behavior_sha256,
            accepted_manifest_behavior_sha256,
        )
    )


def _complete(
    artifacts: NativeGymArtifactPaths,
    behavior_sha256: str | None = None,
    shard_manifests: Sequence[PurePosixPath] = (),
    completion_artifacts: Mapping[str, PurePosixPath] | None = None,
    manifest_source: str | None = None,
    manifest_behavior_sha256: str | None = None,
    accepted_behavior_sha256: Sequence[str] = (),
    accepted_manifest_behavior_sha256: Sequence[str] = (),
) -> str:
    return _worker(
        *_completion_arguments(
            "complete",
            artifacts,
            behavior_sha256,
            accepted_behavior_sha256,
            shard_manifests,
            completion_artifacts,
            manifest_source,
            manifest_behavior_sha256,
            accepted_manifest_behavior_sha256,
        )
    )


def _prepare(params: RolloutConfig, chunk_index: int) -> str:
    artifacts = _shard_artifacts(params, chunk_index)
    prepared = artifacts.rollouts.with_suffix("") / "preprocessed_datasets" / "train.jsonl"
    manifest = _shard_manifest(params, chunk_index)
    arguments: list[object] = [
        "prepare",
        "--source",
        params.input_data,
        "--output",
        prepared,
        "--manifest",
        manifest,
        "--chunk-index",
        chunk_index,
        "--num-chunks",
        params.num_chunks,
        "--num-repeats",
        params.num_repeats,
        "--rollout-config-sha256",
        _rollout_config_sha256(params),
        "--accept-rollout-config-sha256",
        _legacy_rollout_config_sha256(params),
        "--nvflow-settings-sha256",
        _nvflow_settings_sha256(params),
        "--gym-run-manifest",
        run_manifest_path_for(artifacts.rollouts),
    ]
    if params.max_num_samples is not None:
        arguments.extend(("--max-num-samples", params.max_num_samples))
    if params.allow_empty_input:
        arguments.append("--allow-empty")
    orphan_checks = " || ".join(
        f"[ -e {shlex.quote(path.as_posix())} ]"
        for path in (
            artifacts.rollouts,
            artifacts.materialized_inputs,
            artifacts.failures,
            artifacts.completion,
        )
    )
    orphan_guard = (
        f"if [ ! -f {shlex.quote(manifest.as_posix())} ] && "
        f"{{ {orphan_checks}; }}; then\n"
        f'  echo "ERROR: rollout artifacts exist without identity manifest {manifest}; '
        'use a new output directory or remove the orphan artifacts" >&2\n'
        "  exit 1\n"
        "fi\n"
    )
    return f"{orphan_guard}{_worker(*arguments)}"


def _policy_judge_routes(params: RolloutConfig) -> dict[str, Any]:
    """Apply explicit policy routes before Gym validates the provider's judge references."""
    routes: dict[str, Any] = {}
    if params.judge is not None:
        return routes
    # The binding request is base64 encoded. Keep unrelated settings, including
    # credentials that the plan redactor would no longer see, out of it.
    for path, value in _flatten("", params.gym_overrides).items():
        if path.endswith(".judge_model_server.name") and value == "policy_model":
            parent = routes
            for key in path.split(".")[:-1]:
                parent = parent.setdefault(key, {})
            parent["name"] = value
    return routes


def _write_dataset_config(params: RolloutConfig, chunk_index: int) -> str:
    artifacts = _shard_artifacts(params, chunk_index)
    prepared = artifacts.rollouts.with_suffix("") / "preprocessed_datasets" / "train.jsonl"
    dataset_config = artifacts.rollouts.parent / "dataset_config.yaml"
    return render_runtime_binding_command(
        config_paths=params.config_paths,
        config_overrides=_policy_judge_routes(params),
        agent_name=params.agent_name,
        output_config=dataset_config,
        output_binding=artifacts.rollouts.parent / "gym_binding.json",
        datasets=(
            {
                "name": "nvflow",
                "type": "train",
                "license": "TBD",
                "jsonl_fpath": prepared.as_posix(),
            },
        ),
        judge_model_name="judge_model" if params.judge is not None else "policy_model",
    )


def _rollout_command(
    params: RolloutConfig,
    chunk_index: int,
    policy_url: OverrideValue | None,
    judge_url: OverrideValue | None,
    *,
    route_around: bool = False,
    judges: int = 1,
) -> str:
    artifacts = _shard_artifacts(params, chunk_index)
    arguments: list[ArgumentValue] = [
        "--agent",
        params.agent_name,
        "--split",
        "train",
        "--output",
        artifacts.rollouts,
        "--num-repeats",
        params.num_repeats,
        "--resume",
        "--no-health-check",
    ]
    if params.num_chunks > 1:
        arguments.append("--disable-aggregation")
    if params.concurrency is not None:
        arguments.extend(("--concurrency", params.concurrency))
    overrides = _model_overrides(
        params, policy_url, judge_url, route_around=route_around, judges=judges
    )
    overrides.update(_flatten("responses_create_params", params.responses_create_params))
    return render_gym_command(
        "gym",
        "eval",
        "run",
        config_paths=(
            *params.config_paths,
            artifacts.rollouts.parent / "dataset_config.yaml",
        ),
        args=arguments,
        overrides=overrides,
    )


GYM_STARTUP_ATTEMPTS = 3
# A background job ignores Ctrl-C in a non-interactive shell, which bash can't undo;
# this restores it before Gym starts, and Gym stops its servers on it as on SIGTERM.
_RESTORE_CTRL_C = (
    "python3 -c 'import os, signal, sys; "
    "[signal.signal(s, signal.SIG_DFL) for s in (signal.SIGINT, signal.SIGQUIT)]; "
    "os.execvp(sys.argv[1], sys.argv[1:])'"
)
# Every judge of the job is gone: the job ends. Gym's own exit codes, 75 and 76
# among them, mean something else, so NVFlow's are apart from them.
SERVERS_DOWN_EXIT_STATUS = 91
# The client's own policy is gone: only its chunk ends, and a follow-up job resumes it.
CHUNK_STOPPED_EXIT_STATUS = 92


def _server_watcher(
    policy_url: str | None,
    judge_urls: Sequence[str],
    *,
    policy_exit: str | None = None,
    judge_exits: Sequence[str] = (),
    interval: float = HEALTH_CHECK_INTERVAL_SECONDS,
    misses: int = MISSED_HEALTH_CHECKS,
    startup_poll: float = HEALTH_CHECK_STARTUP_POLL_SECONDS,
) -> str:
    """Return bash functions that tell the script when servers it needs are gone.

    A server is gone when it fails *misses* checks in a row after answering, or
    when its step writes its exit file (*policy_exit*, *judge_exits*; a job with
    judges keeps such a step running). Exit files are checked every
    *startup_poll* seconds and health every *interval*, the policy's and the
    judges' failures counted apart. The policy gone sends ``SIGUSR2`` to
    ``$NVFLOW_SCRIPT_PID``, and every judge gone sends ``SIGUSR1``. The judges are
    those Gym uses, listed by index in ``$NVFLOW_JUDGES_IN_USE``.
    """
    every = "the judge" if len(judge_urls) == 1 else "every judge"
    judge_checks = "".join(
        f'  nvflow_judge_in_use {index} && nvflow_server_up "{url}" && return 0\n'
        for index, url in enumerate(judge_urls)
    )
    exited, judges_exited = [], ""
    if judge_exits:
        still_up = "".join(
            f'  nvflow_judge_in_use {index} && [ ! -f "{path}" ] && return 1\n'
            for index, path in enumerate(judge_exits)
        )
        judges_exited = f"nvflow_judges_exited() {{\n{still_up}  return 0\n}}\n"
        exited.append(
            f'if nvflow_judges_exited; then nvflow_signal USR1 "{every} exited; ending the job"; return 0; fi'
        )
    if policy_exit:
        exited.append(
            f'if [ -f "{policy_exit}" ]; then nvflow_signal USR2 "the policy exited; stopping this chunk"; return 0; fi'
        )
    seen, checks, verdicts = [], [], []
    failed = 'echo "[nvflow] Health check failed (${0}_misses/{1}): {2}" >&2'
    if policy_url:
        seen.append(f'[ -n "$policy_seen" ] || ! nvflow_server_up "{policy_url}" || policy_seen=1')
        checks.append(
            f'if nvflow_server_up "{policy_url}"; then policy_misses=0; '
            f"else policy_misses=$((policy_misses + 1)); {failed.format('policy', misses, 'the policy')}; fi"
        )
        verdicts.append(
            f'if [ "$policy_misses" -ge {misses} ]; then '
            'nvflow_signal USR2 "the policy stopped answering; stopping this chunk"; return 0; fi'
        )
    if judge_urls:
        seen.append('[ -n "$judge_seen" ] || ! nvflow_judge_up || judge_seen=1')
        checks.append(
            "if nvflow_judge_up; then judge_misses=0; "
            f"else judge_misses=$((judge_misses + 1)); {failed.format('judge', misses, every)}; fi"
        )
        # Every judge gone ends the job, which the policy's verdict would only stop a chunk of.
        verdicts.insert(
            0,
            f'if [ "$judge_misses" -ge {misses} ]; then '
            f'nvflow_signal USR1 "{every} stopped answering; ending the job"; return 0; fi',
        )
    exited_lines = "".join(f"  {line}\n" for line in exited)
    seen_lines = "\n".join(f"    {line}" for line in seen)
    check_lines = "\n".join(f"    {line}" for line in checks + verdicts)
    checks_every = max(1, round(interval / startup_poll))
    in_use = " ".join(str(index) for index in range(len(judge_urls)))
    return f"""NVFLOW_JUDGES_IN_USE="{in_use}"
nvflow_server_up() {{
  {HEALTH_CHECK_CURL} "${{1%/v1}}/health" >/dev/null 2>&1 &
  nvflow_child=$!
  wait "$nvflow_child"
}}
nvflow_judge_in_use() {{
  case " $NVFLOW_JUDGES_IN_USE " in *" $1 "*) return 0 ;; esac
  return 1
}}
nvflow_judge_up() {{
{judge_checks}  return 1
}}
{judges_exited}nvflow_pause() {{
  sleep "$1" &
  nvflow_child=$!
  wait "$nvflow_child"
}}
nvflow_signal() {{
  echo "[nvflow] $2" >&2
  kill -"$1" "$NVFLOW_SCRIPT_PID" 2>/dev/null || true
}}
nvflow_servers_exited() {{
{exited_lines}  return 1
}}
nvflow_watch_servers() {{
  trap 'kill "${{nvflow_child:-}}" 2>/dev/null; exit 0' TERM
  local polls=0 policy_misses=0 judge_misses=0
  local policy_seen={"" if policy_url else 1} judge_seen={"" if judge_urls else 1}
  until [ -n "$policy_seen" ] && [ -n "$judge_seen" ]; do
    kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null || return 0
    if nvflow_servers_exited; then return 0; fi
{seen_lines}
    [ -n "$policy_seen" ] && [ -n "$judge_seen" ] || nvflow_pause {startup_poll}
  done
  while nvflow_pause {startup_poll} && kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null; do
    if nvflow_servers_exited; then return 0; fi
    polls=$((polls + 1))
    [ $((polls % {checks_every})) -eq 0 ] || continue
{check_lines}
  done
}}"""


def _choose_judges(
    judge_urls: Sequence[str],
    judge_exits: Sequence[str],
    *,
    grace: float = JUDGE_STARTUP_GRACE_SECONDS,
    limit: float = JUDGE_STARTUP_LIMIT_SECONDS,
    poll: float = HEALTH_CHECK_STARTUP_POLL_SECONDS,
) -> str:
    """Return bash that starts Gym with the judges that answered.

    Gym's startup waits for every judge it is given, so a judge that never comes
    up would stall the job. A judge that exited, or is still silent *grace* seconds
    after another answered, is left out, and the watcher no longer checks it. No
    judge answering in *limit* seconds ends the job.
    """
    checks = "\n".join(
        f'    if nvflow_server_up "{url}"; then ready="${{ready:+$ready,}}{url}" in_use="$in_use {index}"; '
        f'elif [ ! -f "{exit_file}" ]; then waiting=1; fi'
        for index, (url, exit_file) in enumerate(zip(judge_urls, judge_exits, strict=True))
    )
    return f"""nvflow_choose_judges() {{
  local ready waiting in_use answered="" started=$SECONDS
  while :; do
    ready="" waiting="" in_use=""
{checks}
    [ -z "$ready" ] || [ -n "$answered" ] || answered=$SECONDS
    [ -n "$waiting" ] || break
    if [ -n "$answered" ]; then
      [ $((SECONDS - answered)) -lt {int(grace)} ] || break
    else
      [ $((SECONDS - started)) -lt {int(limit)} ] || break
    fi
    sleep {poll}
  done
  if [ -z "$ready" ]; then
    echo "[nvflow] No judge answered; ending the job" >&2
    exit {SERVERS_DOWN_EXIT_STATUS}
  fi
  NVFLOW_JUDGE_URLS="[$ready]" NVFLOW_JUDGES_IN_USE="$in_use"
  echo "[nvflow] Starting NeMo Gym with judges $NVFLOW_JUDGE_URLS" >&2
}}
nvflow_choose_judges"""


def _with_startup_retry(command: str, rollouts: PurePosixPath, watcher: str | None = None) -> str:
    """Run a Gym collection, starting it again when it exits before collecting a rollout.

    Gym picks its servers' ports by probing and binds them a moment later, so a
    process on the same node can take a port in between. Each attempt picks a
    new head port; ``NVFLOW_GYM_RETRY_DELAY`` overrides the random pause.

    With *watcher* (``_server_watcher``), Gym runs in the background so a stop
    reaches it at once, and the script ends without starting Gym again: with
    ``SERVERS_DOWN_EXIT_STATUS`` on the watcher's ``SIGUSR1``, with
    ``CHUNK_STOPPED_EXIT_STATUS`` on its ``SIGUSR2``, and with 130 after Ctrl-C,
    once Gym has stopped. A Gym that has already finished keeps its result.
    """
    path = shlex.quote(rollouts.as_posix())
    start, run, settle, check, stop, end = "", command, "", "", "", ""
    if watcher is not None:
        start = f"""{watcher}
nvflow_stop_watch() {{
  trap '' USR1 USR2
  kill "$NVFLOW_WATCH_PID" 2>/dev/null || true
  wait "$NVFLOW_WATCH_PID" 2>/dev/null || true
  trap - USR1 USR2
}}
nvflow_stop() {{
  NVFLOW_STOP_STATUS=$1
  if [ -n "$NVFLOW_GYM_PID" ] && kill -0 "$NVFLOW_GYM_PID" 2>/dev/null; then
    echo "[nvflow] Stopping NeMo Gym" >&2
    kill -TERM "$NVFLOW_GYM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$NVFLOW_GYM_PID" 2>/dev/null || break; sleep 1; done
    ! kill -0 "$NVFLOW_GYM_PID" 2>/dev/null || kill -KILL "$NVFLOW_GYM_PID" 2>/dev/null || true
    exit "$1"
  fi
}}
NVFLOW_GYM_PID="" NVFLOW_STOP_STATUS=""
# This shell's PID, which $$ isn't in a subshell; bash 3 has no $BASHPID.
NVFLOW_SCRIPT_PID=$(exec sh -c 'echo "$PPID"')
trap 'nvflow_stop {SERVERS_DOWN_EXIT_STATUS}' USR1
trap 'nvflow_stop {CHUNK_STOPPED_EXIT_STATUS}' USR2
trap 'NVFLOW_STOP_STATUS=130' INT
nvflow_watch_servers &
NVFLOW_WATCH_PID=$!
"""
        run = (
            f"{_RESTORE_CTRL_C} {command} &\n"
            "  NVFLOW_GYM_PID=$!\n"
            "  # A stop that came while Gym was starting, which found no Gym to stop.\n"
            '  [ -z "$NVFLOW_STOP_STATUS" ] || nvflow_stop "$NVFLOW_STOP_STATUS"\n'
            '  wait "$NVFLOW_GYM_PID"'
        )
        settle = """
  if [ -n "$NVFLOW_STOP_STATUS" ] && [ "$NVFLOW_GYM_STATUS" -gt 128 ]; then
    # The stop interrupted the wait; Gym's own status decides.
    wait "$NVFLOW_GYM_PID" 2>/dev/null
    NVFLOW_WAITED=$?
    [ "$NVFLOW_WAITED" -eq 127 ] || NVFLOW_GYM_STATUS=$NVFLOW_WAITED
  fi
  NVFLOW_GYM_PID=\"\""""
        check = (
            '\n  [ -z "$NVFLOW_STOP_STATUS" ] || { nvflow_stop_watch; exit "$NVFLOW_STOP_STATUS"; }'
        )
        stop = "nvflow_stop_watch\n    "
        end = "\nnvflow_stop_watch"
    return f"""{start}nvflow_rows() {{ if [ -f "$1" ]; then wc -l < "$1" | tr -d ' '; else echo 0; fi; }}
NVFLOW_GYM_ATTEMPT=1
while :; do{check}
  NVFLOW_ROLLOUT_HEAD_PORT=$(find_free_port)
  NVFLOW_ROWS_BEFORE=$(nvflow_rows {path})
  set +e
  {run}
  NVFLOW_GYM_STATUS=$?{settle}
  set -e
  if [ "$NVFLOW_GYM_STATUS" -eq 0 ]; then
    break
  fi{check}
  if [ "$(nvflow_rows {path})" -ne "$NVFLOW_ROWS_BEFORE" ] || [ "$NVFLOW_GYM_ATTEMPT" -ge {GYM_STARTUP_ATTEMPTS} ]; then
    {stop}exit "$NVFLOW_GYM_STATUS"
  fi
  NVFLOW_GYM_ATTEMPT=$((NVFLOW_GYM_ATTEMPT + 1))
  echo "WARNING: NeMo Gym exited with status $NVFLOW_GYM_STATUS before collecting a rollout; starting it again (attempt $NVFLOW_GYM_ATTEMPT of {GYM_STARTUP_ATTEMPTS})" >&2
  sleep "${{NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}}"
done{end}"""


def _collection_script(
    params: RolloutConfig,
    chunk_index: int,
    policy_url: OverrideValue | None,
    judge_url: OverrideValue | None,
    *,
    port_preamble: str,
    watched_policy: str | None = None,
    watched_judges: Sequence[str] = (),
    policy_exit: str | None = None,
    judge_exits: Sequence[str] = (),
    route_around: bool = False,
) -> str:
    """Return a chunk's collection script.

    *watched_policy* and *watched_judges* are the URLs of the servers NVFlow
    started for the job, and *policy_exit* and *judge_exits* the files their steps
    write when they exit, in a job with judges. The chunk stops when its policy is
    gone, and the job ends when every judge is; Gym starts with the judges that
    answered. *route_around* lets Gym move sessions off a judge that fails.
    """
    artifacts = _shard_artifacts(params, chunk_index)
    manifest = _shard_manifest(params, chunk_index)
    watcher = None
    if watched_policy or watched_judges:
        watcher = _server_watcher(
            watched_policy, watched_judges, policy_exit=policy_exit, judge_exits=judge_exits
        )
        if len(watched_judges) > 1:
            readiness = params.gym_overrides.get("model_endpoint_readiness_timeout_seconds")
            limit = readiness if isinstance(readiness, int | float) and readiness > 0 else None
            watcher += "\n" + _choose_judges(
                watched_judges, judge_exits, limit=limit or JUDGE_STARTUP_LIMIT_SECONDS
            )
    empty_probe = (
        "import json,sys;"
        "data=json.load(open(sys.argv[1]));"
        "raise SystemExit(data['selected_row_count'] != 0)"
    )
    empty_completion = "\n".join(
        f": > {shlex.quote(path.as_posix())}"
        for path in (artifacts.materialized_inputs, artifacts.rollouts, artifacts.failures)
    )
    repairs = "\n".join(
        f"[ ! -e {shlex.quote(path.as_posix())} ] || {_worker('repair', '--jsonl', path)}"
        for path in (artifacts.rollouts, artifacts.failures)
    )
    selection_cleanup = (
        f"rm -f {shlex.quote(params.layout.dataset_completion.as_posix())}"
        if params.dataset_selection
        else ":"
    )
    return f"""set -euo pipefail
{_reject_legacy_layout(params)}
{selection_cleanup}
{_prepare(params, chunk_index)}
if python3 -c {shlex.quote(empty_probe)} {shlex.quote(manifest.as_posix())}; then
  mkdir -p {shlex.quote(artifacts.rollouts.parent.as_posix())}
  {empty_completion}
  {_complete(artifacts, shard_manifests=(manifest,), manifest_source=params.input_data, **_rollout_checks(params))}
  exit 0
fi
if [ -f {shlex.quote(artifacts.completion.as_posix())} ]; then
  if {_validate(artifacts, shard_manifests=(manifest,), manifest_source=params.input_data, **_rollout_checks(params))}; then
    exit 0
  fi
  echo "WARNING: removing invalid completion marker {artifacts.completion}" >&2
  rm -f {shlex.quote(artifacts.completion.as_posix())}
fi
{params.installation_command or "true"}
cd {shlex.quote(NATIVE_GYM_SOURCE_ROOT)}
{_write_dataset_config(params, chunk_index)}
{repairs}
{SHELL_FIND_FREE_PORT}
{port_preamble}cd {shlex.quote(NATIVE_GYM_SOURCE_ROOT)}
{_with_startup_retry(_rollout_command(params, chunk_index, policy_url, judge_url, route_around=route_around, judges=len(watched_judges)), artifacts.rollouts, watcher)}
{_complete(artifacts, shard_manifests=(manifest,), manifest_source=params.input_data, **_rollout_checks(params))}
"""


@dataclass(kw_only=True)
class NativeCollectionScript(BaseJobScript):
    """Lazily bind managed endpoint hostnames after heterogeneous planning."""

    params: RolloutConfig
    chunk_index: int
    job_label: str
    log_dir: str
    policy_server: ServerScript | None = None
    # The judges NVFlow serves for the job, with each one's port-file label, and
    # every chunk of the job.
    judge_servers: tuple[ServerScript, ...] = ()
    judge_labels: tuple[str, ...] = ()
    job_chunks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        def build() -> str:
            policy_url: OverrideValue | None = self.params.policy.base_url
            judge_url: OverrideValue | None = (
                None if self.params.judge is None else self.params.judge.base_url
            )
            servers = []
            if self.policy_server is not None:
                policy_url = shell_variable("NVFLOW_POLICY_URL")
                servers.append(
                    ServerAddress(
                        "POLICY",
                        "Policy",
                        "policy",
                        self.job_label,
                        self.policy_server.hostname_ref(),
                    )
                )
            several = len(self.judge_servers) > 1
            judges = [
                f"JUDGE_{index}" if several else "JUDGE" for index in range(len(self.judge_servers))
            ]
            for index, (variable, label, server) in enumerate(
                zip(judges, self.judge_labels, self.judge_servers, strict=True)
            ):
                servers.append(
                    ServerAddress(
                        variable,
                        f"Judge {index}" if several else "Judge",
                        "judge",
                        label,
                        server.hostname_ref(),
                    )
                )
            preamble = _read_server_addresses(self.log_dir, servers)
            if self.policy_server is not None:
                preamble += 'NVFLOW_POLICY_URL="http://$POLICY_HOST:$POLICY_PORT/v1"\n'
            judge_urls = [f"NVFLOW_{variable}_URL" for variable in judges]
            for variable, url in zip(judges, judge_urls, strict=True):
                preamble += f'{url}="http://${variable}_HOST:${variable}_PORT/v1"\n'
            if several:
                listed = ",".join(f"${url}" for url in judge_urls)
                preamble += f'NVFLOW_JUDGE_URLS="[{listed}]"\n'
                judge_url = shell_variable("NVFLOW_JUDGE_URLS")
            elif judge_urls:
                judge_url = shell_variable(judge_urls[0])
            # A job with judges keeps a server's step running after it exits, so the
            # step's exit file tells the client. Route-around is on with one judge too,
            # so a run whose jobs regroup keeps the Gym settings its resume checks.
            shared = bool(self.judge_servers)
            script = _collection_script(
                self.params,
                self.chunk_index,
                policy_url,
                judge_url,
                port_preamble=preamble,
                watched_policy=None if self.policy_server is None else "$NVFLOW_POLICY_URL",
                watched_judges=tuple(f"${url}" for url in judge_urls),
                policy_exit=(
                    server_exit_file(self.log_dir, "policy", self.job_label)
                    if shared and self.policy_server is not None
                    else None
                ),
                judge_exits=tuple(
                    server_exit_file(self.log_dir, "judge", label) for label in self.judge_labels
                ),
                route_around=shared,
            )
            if len(self.job_chunks) > 1:
                script = _finish_together(script, self.chunk_index, self.job_chunks, self.log_dir)
            return script

        self.set_inline(build)
        super().__post_init__()


def _finish_together(
    script: str,
    chunk_index: int,
    chunks: Sequence[int],
    marker_dir: str,
    *,
    poll_seconds: float = 30,
) -> str:
    """Hold a client whose chunk has ended until every chunk of its job has.

    nemo-run's batch script ends the job shortly after any of its steps ends,
    which would stop the chunks still running. A chunk ends when it is done, when
    its own policy is gone, or when its client fails; the next follow-up job
    resumes it. A client whose judges are gone, or that Ctrl-C stopped, ends the
    job at once.
    """

    def marker(chunk: int) -> str:
        return (
            f'"{marker_dir}/.chunk_{chunk}_ended_${{SLURM_JOB_ID:-}}_${{SLURM_RESTART_COUNT:-0}}"'
        )

    others = [chunk for chunk in chunks if chunk != chunk_index]
    waiting = " && ".join(f"[ -f {marker(chunk)} ]" for chunk in others)
    listed = ", ".join(str(chunk) for chunk in others)
    return f"""(
{script}
)
NVFLOW_CHUNK_STATUS=$?
case "$NVFLOW_CHUNK_STATUS:${{NVFLOW_ENGINE:-}}" in
  *:ray | {SERVERS_DOWN_EXIT_STATUS}:* | 130:*) ;;
  *)
    if ! touch {marker(chunk_index)}; then
      echo "ERROR: cannot record that chunk {chunk_index} has ended in {marker_dir}" >&2
      exit 1
    fi
    echo "[nvflow] Chunk {chunk_index} ended with status $NVFLOW_CHUNK_STATUS; waiting for chunks {listed} of this job" >&2
    until {waiting}; do sleep {poll_seconds}; done
    ;;
esac
exit "$NVFLOW_CHUNK_STATUS"
"""


def _server_script(
    endpoint: ModelEndpoint | None,
    cluster_config: dict[str, Any],
    *,
    log_dir: str,
    job_label: str,
    done_guard: str,
) -> ServerScript | None:
    if endpoint is None or not endpoint.nvflow_deployed:
        return None
    config = {
        "model_path": endpoint.model,
        "num_gpus": endpoint.num_gpus,
        "server_nodes": endpoint.server_nodes,
        **endpoint.gym_model.get("vllm_serve_kwargs", {}),
    }
    script = make_server_script(
        config,
        cluster_config,
        role=endpoint.role,
        server_type=endpoint.server_type or "vllm",
        log_dir=log_dir,
        job_label=job_label,
        environment=endpoint.gym_model.get("vllm_serve_env_vars"),
    )
    script.set_inline(f"{done_guard}\n{script.inline}")
    return script


def _chunk_done(params: RolloutConfig, artifacts: NativeGymArtifactPaths) -> str:
    manifest = artifacts.rollouts.parent.parent / "manifest.json"
    return (
        f"[ -f {shlex.quote(artifacts.completion.as_posix())} ] && "
        f"{_validate(artifacts, shard_manifests=(manifest,), manifest_source=params.input_data, **_rollout_checks(params))}"
    )


def _done_guard(params: RolloutConfig, artifacts: NativeGymArtifactPaths) -> str:
    return f"if {_chunk_done(params, artifacts)}; then\n  exit 0\nfi"


def _keep_step(status: str, note: str) -> str:
    """Keep a server's Slurm step running once the server is no longer needed or has stopped.

    nemo-run's batch script ends the job about 20-40 seconds after any of its steps
    ends, so in a job with judges, a finished chunk's policy server or a server
    that exited would end the job.
    """
    return (
        f'[ "${{NVFLOW_ENGINE:-}}" != "ray" ] || exit {status}\n'
        f"{note}\n"
        "while :; do sleep 3600; done"
    )


def _idle_when_done(params: RolloutConfig, chunk_index: int) -> str:
    note = f'echo "[nvflow] Chunk {chunk_index} is done; its policy server idles until the job ends" >&2'
    keep = _keep_step("0", note).replace("\n", "\n  ")
    return f"if {_chunk_done(params, _shard_artifacts(params, chunk_index))}; then\n  {keep}\nfi"


def _all_done_guard(params: RolloutConfig, chunks: Sequence[int]) -> str:
    done = " && ".join(_chunk_done(params, _shard_artifacts(params, chunk)) for chunk in chunks)
    return f"if {done}; then\n  exit 0\nfi"


def _stay_up(server: ServerScript, exit_file: str, name: str) -> None:
    """Have *server*, in a job with judges, record its exit for the clients and keep its step."""
    note = (
        f'echo "[nvflow] {name} exited with status $NVFLOW_SERVER_STATUS; the job carries on" >&2'
    )
    # On Ray the file's name has no job ID, so a rerun would find the last run's file.
    server.set_inline(
        f'rm -f "{exit_file}"\n{server.inline}\nNVFLOW_SERVER_STATUS=$?\n'
        f'touch "{exit_file}" 2>/dev/null || true\n' + _keep_step('"$NVFLOW_SERVER_STATUS"', note)
    )


def _server_container(params: RolloutConfig, endpoint: ModelEndpoint) -> str | None:
    return endpoint.container or (
        params.vllm_container if endpoint.server_type == "vllm" else endpoint.server_type
    )


def _groups(
    params: RolloutConfig,
    client_script: BaseJobScript,
    policy_server: ServerScript | None,
    *,
    group_name: str,
    log_dir: str,
    cluster_config: dict[str, Any],
    retry_attempt: bool,
) -> list[Any]:
    from nemo_skills.pipeline.utils.declarative import Command, CommandGroup, HardwareConfig

    hardware_sbatch_kwargs = dependency_sbatch_kwargs(
        parse_extra_sbatch_args(cluster_config),
        continue_after_failure=retry_attempt,
    )
    gym_gpus = sum(
        endpoint.num_gpus
        for endpoint in (params.policy, params.judge)
        if endpoint is not None and endpoint.gym_deployed
    )
    groups: list[CommandGroup] = []

    client = Command(
        script=client_script,
        container=params.client_container,
        name=f"{group_name}-client",
    )
    if gym_gpus or policy_server is None:
        groups.append(
            CommandGroup(
                commands=[client],
                hardware=HardwareConfig(
                    num_gpus=gym_gpus,
                    num_nodes=1,
                    sbatch_kwargs=hardware_sbatch_kwargs,
                ),
                name=group_name,
                log_dir=log_dir,
            )
        )
    if policy_server is not None:
        commands = [
            Command(
                script=policy_server,
                container=_server_container(params, params.policy),
                name=f"{group_name}-policy",
            )
        ]
        if not gym_gpus:
            commands.append(client)
        groups.append(
            CommandGroup(
                commands=commands,
                hardware=HardwareConfig(
                    num_gpus=params.policy.num_gpus,
                    num_nodes=params.policy.server_nodes,
                    sbatch_kwargs=hardware_sbatch_kwargs,
                ),
                name=f"{group_name}-policy",
                log_dir=log_dir,
            )
        )
    return groups


def _job(
    groups: list[Any],
    *,
    name: str,
    role: str,
    dependencies: list[Any] | None,
) -> dict[str, Any]:
    key = "group" if len(groups) == 1 else "groups"
    return {
        "name": name,
        "role": role,
        key: groups[0] if len(groups) == 1 else groups,
        "dependencies": dependencies,
    }


def _build_attempt(
    params: RolloutConfig,
    cluster_config: dict[str, Any],
    *,
    chunk_index: int,
    attempt: int,
    expname: str,
    dependencies: list[Any] | None,
) -> dict[str, Any]:
    artifacts = _shard_artifacts(params, chunk_index)
    label = f"job-0-collect-rollouts-chunk-{chunk_index}-attempt-{attempt}"
    log_dir = params.layout.attempt_logs_dir(chunk_index, attempt).as_posix()
    guard = _done_guard(params, artifacts)
    policy_server = _server_script(
        params.policy,
        cluster_config,
        log_dir=log_dir,
        job_label=label,
        done_guard=guard,
    )
    client = NativeCollectionScript(
        params=params,
        chunk_index=chunk_index,
        job_label=label,
        log_dir=log_dir,
        policy_server=policy_server,
    )
    groups = _groups(
        params,
        client,
        policy_server,
        group_name=label,
        log_dir=log_dir,
        cluster_config=cluster_config,
        retry_attempt=attempt > 0,
    )
    return _job(
        groups,
        name=f"{expname}-{label}",
        role="collect-rollouts",
        dependencies=dependencies,
    )


@dataclass(frozen=True, slots=True)
class _RolloutGroup:
    """Chunks that run in one job, with the judges it starts for them."""

    index: int
    chunks: tuple[int, ...]
    judges: int


def _even_parts(total: int, parts: int) -> list[int]:
    """Split *total* into *parts* sizes that differ by at most one, the larger first."""
    size, extra = divmod(total, parts)
    return [size + (index < extra) for index in range(parts)]


def _rollout_groups(params: RolloutConfig, chunks: Sequence[int]) -> tuple[_RolloutGroup, ...]:
    """Split *chunks* into jobs.

    K chunks share the N judges NVFlow serves, ``judge_servers`` or one per chunk,
    in min(K, N) jobs. The judges scale with the chunks left, so a relaunch of 4
    chunks from a run of 24 chunks and 6 judges starts one. Without a judge NVFlow
    serves, every chunk is a job of its own.
    """
    if params.judge is None or not params.judge.nvflow_deployed:
        return tuple(_RolloutGroup(index=chunk, chunks=(chunk,), judges=0) for chunk in chunks)
    if not chunks:
        return ()
    servers = params.judge_servers or params.num_chunks
    judges = max(1, math.ceil(len(chunks) * servers / params.num_chunks))
    count = min(len(chunks), judges)
    groups = []
    start = 0
    for index, (size, share) in enumerate(
        zip(_even_parts(len(chunks), count), _even_parts(judges, count), strict=True)
    ):
        groups.append(
            _RolloutGroup(index=index, chunks=tuple(chunks[start : start + size]), judges=share)
        )
        start += size
    return tuple(groups)


def _build_group_attempt(
    params: RolloutConfig,
    cluster_config: dict[str, Any],
    *,
    group: _RolloutGroup,
    attempt: int,
    expname: str,
    dependencies: list[Any] | None,
) -> dict[str, Any]:
    """Build one attempt of a job whose chunks share its judges.

    Each chunk has its policy server and client, on the policy's nodes; each
    client reaches the job's judges. A server's step outlives its server, so one
    policy gone stops only its chunk, and the job ends once every judge is gone.
    """
    from nemo_skills.pipeline.utils.declarative import Command, CommandGroup, HardwareConfig

    assert params.judge is not None
    label = f"job-0-collect-rollouts-group-{group.index}-attempt-{attempt}"
    log_dir = params.layout.group_attempt_logs_dir(group.index, attempt).as_posix()
    shared = len(group.chunks) > 1
    sbatch_kwargs = dependency_sbatch_kwargs(
        parse_extra_sbatch_args(cluster_config),
        continue_after_failure=attempt > 0,
    )
    judge_labels = tuple(f"{label}-judge-{index}" for index in range(group.judges))
    judges = []
    for index, judge_label in enumerate(judge_labels):
        judge = _server_script(
            params.judge,
            cluster_config,
            log_dir=log_dir,
            job_label=judge_label,
            done_guard=_all_done_guard(params, group.chunks),
        )
        assert judge is not None
        _stay_up(judge, server_exit_file(log_dir, "judge", judge_label), f"Judge {index}")
        judges.append(judge)

    groups: list[CommandGroup] = []
    # Clients with no GPUs of their own run beside the first judge.
    unplaced: list[Command] = []
    for chunk in group.chunks:
        chunk_label = f"{label}-chunk-{chunk}"
        policy = _server_script(
            params.policy,
            cluster_config,
            log_dir=log_dir,
            job_label=chunk_label,
            done_guard=(
                _idle_when_done(params, chunk)
                if shared
                else _done_guard(params, _shard_artifacts(params, chunk))
            ),
        )
        if policy is not None:
            _stay_up(
                policy, server_exit_file(log_dir, "policy", chunk_label), f"Chunk {chunk}'s policy"
            )
        client = Command(
            script=NativeCollectionScript(
                params=params,
                chunk_index=chunk,
                job_label=chunk_label,
                log_dir=log_dir,
                policy_server=policy,
                judge_servers=tuple(judges),
                judge_labels=judge_labels,
                job_chunks=group.chunks if shared else (),
            ),
            container=params.client_container,
            name=f"{chunk_label}-client",
        )
        if policy is not None:
            commands = [
                Command(
                    script=policy,
                    container=_server_container(params, params.policy),
                    name=f"{chunk_label}-policy",
                ),
                client,
            ]
            hardware = HardwareConfig(
                num_gpus=params.policy.num_gpus,
                num_nodes=params.policy.server_nodes,
                sbatch_kwargs=sbatch_kwargs,
            )
        elif params.policy.gym_deployed:
            commands = [client]
            hardware = HardwareConfig(
                num_gpus=params.policy.num_gpus, num_nodes=1, sbatch_kwargs=sbatch_kwargs
            )
        else:
            unplaced.append(client)
            continue
        groups.append(
            CommandGroup(
                commands=commands,
                hardware=hardware,
                name=commands[0].name,
                log_dir=log_dir,
            )
        )
    for index, (judge_label, judge) in enumerate(zip(judge_labels, judges, strict=True)):
        commands = [
            Command(
                script=judge,
                container=_server_container(params, params.judge),
                name=judge_label,
            ),
            *(unplaced if index == 0 else ()),
        ]
        groups.append(
            CommandGroup(
                commands=commands,
                hardware=HardwareConfig(
                    num_gpus=params.judge.num_gpus,
                    num_nodes=params.judge.server_nodes,
                    sbatch_kwargs=sbatch_kwargs,
                ),
                name=judge_label,
                log_dir=log_dir,
            )
        )
    return _job(
        groups,
        name=f"{expname}-{label}",
        role="collect-rollouts",
        dependencies=dependencies,
    )


def _atomic_cat(paths: Sequence[PurePosixPath], destination: PurePosixPath) -> str:
    quoted_destination = shlex.quote(destination.as_posix())
    sources = " ".join(shlex.quote(path.as_posix()) for path in paths)
    return (
        f"_tmp={quoted_destination}.tmp.$$\n"
        'rm -f "$_tmp"\n'
        "trap 'rm -f \"$_tmp\"' EXIT\n"
        f'cat {sources} > "$_tmp"\n'
        f'mv -f "$_tmp" {quoted_destination}\n'
        "trap - EXIT"
    )


def _aggregation_overrides(
    params: RolloutConfig,
) -> dict[str, OverrideValue]:
    """Configure CPU-only model proxies for environment metric aggregation."""
    unused_model_url = "http://127.0.0.1:1/v1"
    overrides: dict[str, OverrideValue] = {
        "head_server.host": "127.0.0.1",
        "head_server.port": shell_variable("NVFLOW_AGGREGATE_HEAD_PORT"),
        "model_endpoint_readiness_timeout_seconds": 0,
        "policy_base_url": unused_model_url,
        "policy_api_key": "EMPTY",
        "policy_model_name": params.policy.model,
        "skip_venv_if_present": True,
    }
    overrides.update(_flatten("", params.gym_overrides))
    # The proxies above never answer, so no Gym override may make Gym wait for them.
    overrides["model_endpoint_readiness_timeout_seconds"] = 0
    if params.judge is not None:
        prefix = "judge_model.responses_api_models.vllm_model"
        overrides.update(
            {
                f"{prefix}.entrypoint": "app.py",
                f"{prefix}.base_url": unused_model_url,
                f"{prefix}.api_key": "EMPTY",
                f"{prefix}.model": params.judge.model,
                f"{prefix}.return_token_id_information": False,
                f"{prefix}.uses_reasoning_parser": False,
            }
        )
    return overrides


def _server_backed_aggregate(
    params: RolloutConfig,
    shards: Sequence[NativeGymArtifactPaths],
    root: NativeGymArtifactPaths,
) -> str:
    """Run Gym aggregation with only its CPU head, agent, and resource servers."""
    # Empty chunks exit before Gym writes a dataset config. At planning time
    # the input may not exist yet, so choose the overlay on the analysis worker.
    rollout_paths = shlex.join(shard.rollouts.as_posix() for shard in shards)
    dataset_config = ("--config", shell_variable("NVFLOW_AGGREGATE_DATASET_CONFIG"))
    overrides = _aggregation_overrides(params)
    environment_command = render_gym_command(
        "gym",
        "env",
        "start",
        args=dataset_config,
        config_paths=params.aggregation_config_paths,
        overrides=overrides,
    )
    # Gym won't merge into an output whose inputs or failures already sit
    # beside it, so the shards are joined here and Gym only computes metrics.
    aggregate_command = render_gym_command(
        "gym",
        "eval",
        "aggregate",
        args=(
            *dataset_config,
            "--input-glob",
            root.rollouts,
            "--output",
            root.rollouts,
            "--no-health-check",
        ),
        config_paths=params.aggregation_config_paths,
        overrides={**overrides, "merge_shards": False},
    )
    environment_log = params.layout.analyze_logs_dir / "aggregate-environment.log"
    return f"""NVFLOW_AGGREGATE_DATASET_CONFIG=""
for rollout_path in {rollout_paths}; do
  candidate="${{rollout_path%/*}}/dataset_config.yaml"
  if [ -s "$rollout_path" ] && [ -s "$candidate" ]; then
    NVFLOW_AGGREGATE_DATASET_CONFIG="$candidate"
    break
  fi
done
if [ -z "$NVFLOW_AGGREGATE_DATASET_CONFIG" ]; then
  echo "ERROR: No non-empty rollout chunk has a usable dataset_config.yaml" >&2
  exit 1
fi
{_atomic_cat([shard.rollouts for shard in shards], root.rollouts)}
{SHELL_FIND_FREE_PORT}
{SHELL_STOP_BACKGROUND_PROCESS}
{_start_aggregate_environment(environment_command, environment_log)}
{aggregate_command}
cleanup_aggregate_env
trap - EXIT"""


def _start_aggregate_environment(command: str, log: PurePosixPath) -> str:
    """Start Gym's aggregation environment and wait until its servers are ready.

    Like a collection (see ``_with_startup_retry``), an environment that exits
    before it is ready is started again on a new head port.
    """
    quoted_log = shlex.quote(log.as_posix())
    return f"""aggregate_env_pid=""
cleanup_aggregate_env() {{
  if [ -n "$aggregate_env_pid" ]; then
    stop_background_process "$aggregate_env_pid" "Gym aggregation environment"
  fi
}}
trap cleanup_aggregate_env EXIT
aggregate_env_ready=false
for aggregate_env_attempt in $(seq 1 {GYM_STARTUP_ATTEMPTS}); do
  NVFLOW_AGGREGATE_HEAD_PORT=$(find_free_port)
  export NVFLOW_AGGREGATE_HEAD_PORT
  (
    trap - INT TERM
    exec {command}
  ) > {quoted_log} 2>&1 &
  aggregate_env_pid=$!
  for _poll in $(seq 1 600); do
    if grep -Eq 'All [0-9]+ / [0-9]+ servers ready!' {quoted_log}; then
      aggregate_env_ready=true
      break
    fi
    if ! kill -0 "$aggregate_env_pid" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  if [ "$aggregate_env_ready" = true ]; then
    break
  fi
  if kill -0 "$aggregate_env_pid" 2>/dev/null; then
    echo "ERROR: Gym aggregation environment was not ready after 600s; see {log}" >&2
    exit 1
  fi
  if [ "$aggregate_env_attempt" -ge {GYM_STARTUP_ATTEMPTS} ]; then
    echo "ERROR: Gym aggregation environment exited during startup; see {log}" >&2
    exit 1
  fi
  echo "WARNING: Gym aggregation environment exited during startup; starting it again (attempt $((aggregate_env_attempt + 1)) of {GYM_STARTUP_ATTEMPTS})" >&2
  sleep "${{NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}}"
done"""


def _aggregate_shards(
    params: RolloutConfig,
    shards: Sequence[NativeGymArtifactPaths],
    root: NativeGymArtifactPaths,
) -> str:
    """Publish one shard directly or ask Gym to aggregate multiple shards."""
    if len(shards) != 1:
        return _server_backed_aggregate(params, shards, root)
    shard = shards[0]
    fallback = _server_backed_aggregate(params, shards, root)
    return f"""if [ -s {shlex.quote(shard.aggregate_metrics.as_posix())} ]; then
  {_atomic_cat([shard.rollouts], root.rollouts)}
  {_atomic_cat([shard.aggregate_metrics], root.aggregate_metrics)}
else
  {fallback}
fi"""


def _offline_commands(params: RolloutConfig, root: NativeGymArtifactPaths) -> str:
    enrich = (
        ""
        if params.enrich_module is None
        else (
            f'PYTHONPATH="{CONTAINER_CODE_DIR}${{PYTHONPATH:+:$PYTHONPATH}}" '
            f"python3 -m {shlex.quote(params.enrich_module)} "
            f"{shlex.quote(params.input_data)} {shlex.quote(root.rollouts.as_posix())} "
            f"--expected-repeats {params.num_repeats}\n"
        )
    )
    profile = (
        ""
        if params.num_repeats < 2
        else render_gym_command(
            "gym",
            "eval",
            "profile",
            args=("--inputs", root.materialized_inputs, "--rollouts", root.rollouts),
        )
    )
    health = render_gym_command(
        "gym",
        "eval",
        "health-check",
        args=(root.rollouts.parent, "--rollouts-file", root.rollouts.name),
    )
    profile_step = f"{profile}\n" if profile else ""
    return (
        f"{enrich}{profile_step}{health}\n"
        f"{_nvflow_metrics_command(root, params.layout.nvflow_metrics)}"
        f"{_report_command(params, root)}"
    )


def _nvflow_metrics_command(root: NativeGymArtifactPaths, output: PurePosixPath) -> str:
    """Publish Gym's aggregate metrics with the few NVFlow adds."""
    return (
        f'PYTHONPATH="{CONTAINER_CODE_DIR}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f"python3 -m {_NVFLOW_METRICS_MODULE} "
        f"--gym-metrics {shlex.quote(root.aggregate_metrics.as_posix())} "
        f"--rollouts {shlex.quote(root.rollouts.as_posix())} "
        f"--output {shlex.quote(output.as_posix())}\n"
    )


def _report_command(params: RolloutConfig, root: NativeGymArtifactPaths) -> str:
    if params.report_module is None:
        return ""
    return (
        f'PYTHONPATH="{CONTAINER_CODE_DIR}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f"python3 -m {shlex.quote(params.report_module)} "
        f"{shlex.quote(root.rollouts.as_posix())} "
        f"{shlex.quote(root.materialized_inputs.as_posix())} "
        f"{shlex.quote(params.layout.evaluation_analysis_dir.as_posix())} "
        f"--expected-repeats {params.num_repeats}{_report_options_flag(params.report_options)}\n"
    )


def _report_options_flag(options: Mapping[str, Any]) -> str:
    return f" --options {shlex.quote(json.dumps(options, sort_keys=True))}" if options else ""


def _unless_empty(params: RolloutConfig, root: NativeGymArtifactPaths, analysis: str) -> str:
    """Run *analysis* when rows were collected; otherwise publish empty analysis files.

    Gym's aggregation and health check need rollouts, so an allowed empty input
    skips them and still runs the report.
    """
    placeholders = [
        path
        for name, path in _analyzed_completion_artifacts(params, root).items()
        if name not in {"failures", "evaluation_analysis"}
    ]
    parents = " ".join(dict.fromkeys(shlex.quote(path.parent.as_posix()) for path in placeholders))
    writes = "\n".join(
        f"  : > {shlex.quote(path.as_posix())}"
        if path.suffix == ".jsonl"
        else f"  printf '{{}}\\n' > {shlex.quote(path.as_posix())}"
        for path in placeholders
    )
    return f"""if [ -s {shlex.quote(root.materialized_inputs.as_posix())} ]; then
{analysis}
else
  echo "No input rows: publishing empty analysis files" >&2
  mkdir -p {parents}
  : > {shlex.quote(root.rollouts.as_posix())}
{writes}
{_report_command(params, root)}fi"""


def _analyze_script(
    params: RolloutConfig,
) -> str:
    root = _root_artifacts(params)
    shards = [_shard_artifacts(params, index) for index in range(params.num_chunks)]
    validations = "\n".join(
        f"{_prepare(params, index)}\n"
        f"{_validate(shard, shard_manifests=(_shard_manifest(params, index),), manifest_source=params.input_data, **_rollout_checks(params))}"
        for index, shard in enumerate(shards)
    )
    materialized_merge = _atomic_cat(
        [shard.materialized_inputs for shard in shards],
        root.materialized_inputs,
    )
    failures_merge = _atomic_cat([shard.failures for shard in shards], root.failures)
    analysis = f"{_aggregate_shards(params, shards, root)}\n{_offline_commands(params, root)}"
    if params.allow_empty_input:
        analysis = _unless_empty(params, root, analysis)
    blade = build_blade_script(
        command=params.blade_command,
        output_dir=params.output_dir,
        blade_output_dir=params.layout.blade_dir.as_posix(),
        rollouts=root.rollouts.as_posix(),
        materialized_inputs=root.materialized_inputs.as_posix(),
        reward_profile=root.reward_profiling.as_posix(),
    )
    manifests = tuple(_shard_manifest(params, index) for index in range(params.num_chunks))
    selection_evidence_cleanup = (
        f"rm -f {shlex.quote(params.layout.dataset_completion.as_posix())}\n"
        if params.dataset_selection
        else build_dataset_selection_cleanup(
            params.layout.profiled_dataset.as_posix(),
            params.layout.training_dataset.as_posix(),
            params.layout.dataset_selection_report.as_posix(),
            params.layout.dataset_completion.as_posix(),
            params.layout.unprofiled_samples.as_posix(),
        )
    )
    return f"""set -euo pipefail
{_reject_legacy_layout(params)}
{selection_evidence_cleanup}
if [ -f {shlex.quote(root.completion.as_posix())} ]; then
  if {_validate(root, shard_manifests=manifests, completion_artifacts=_analyzed_completion_artifacts(params, root), manifest_source=params.input_data, **_analysis_checks(params))}; then
    exit 0
  else
    echo "WARNING: rebuilding invalid root rollout completion evidence" >&2
    rm -f {shlex.quote(root.completion.as_posix())}
  fi
fi
{validations}
mkdir -p {shlex.quote(params.layout.analyze_outputs_dir.as_posix())} \
  {shlex.quote(params.layout.analyze_logs_dir.as_posix())}
{materialized_merge}
{failures_merge}
{analysis}
{blade}
{_complete(root, shard_manifests=manifests, completion_artifacts=_analyzed_completion_artifacts(params, root), manifest_source=params.input_data, **_analysis_checks(params))}
"""


def _build_analyze(
    params: RolloutConfig,
    *,
    expname: str,
    dependencies: list[Any],
    after_any_end: bool,
) -> dict[str, Any]:
    from nemo_skills.pipeline.utils.declarative import Command, CommandGroup, HardwareConfig

    group = CommandGroup(
        commands=[
            Command(
                script=make_bash_script(
                    _analyze_script(params),
                    installation_command=params.installation_command,
                ),
                container=params.client_container,
                name="job-1-analyze-rollouts",
            )
        ],
        hardware=HardwareConfig(
            num_gpus=0,
            sbatch_kwargs=dependency_sbatch_kwargs(None, continue_after_failure=after_any_end),
        ),
        name="job-1-analyze-rollouts",
        log_dir=params.layout.analyze_logs_dir.as_posix(),
    )
    return _job(
        [group],
        name=f"{expname}-job-1-analyze-rollouts",
        role="analyze-rollouts",
        dependencies=dependencies,
    )


def _build_dataset_selection(
    params: RolloutConfig,
    predecessor: dict[str, Any],
    *,
    expname: str,
) -> dict[str, Any] | None:
    if not params.dataset_selection:
        return None
    from nemo_skills.pipeline.utils.declarative import Command, CommandGroup, HardwareConfig

    selection = dict(params.dataset_selection)
    selection["provenance"] = {
        **dict(selection.get("provenance") or {}),
        "policy_model": params.policy.model,
        "judge_model": (params.judge.model if params.judge else params.policy.model),
        "agent_name": params.agent_name,
    }
    command = build_dataset_selection_cmd(
        source=params.input_data,
        reward_profile=_root_artifacts(params).reward_profiling.as_posix(),
        materialized_inputs=_root_artifacts(params).materialized_inputs.as_posix(),
        rollouts=_root_artifacts(params).rollouts.as_posix(),
        rollout_completion=_root_artifacts(params).completion.as_posix(),
        profiled_output=params.layout.profiled_dataset.as_posix(),
        training_output=params.layout.training_dataset.as_posix(),
        report_output=params.layout.dataset_selection_report.as_posix(),
        completion_output=params.layout.dataset_completion.as_posix(),
        diagnostics_output=params.layout.unprofiled_samples.as_posix(),
        selection=selection,
        responses_create_params_overrides=params.responses_create_params,
    )
    group = CommandGroup(
        commands=[
            Command(
                script=make_bash_script(command),
                container=params.dataset_selection_container,
                name="job-2-build-training-dataset",
            )
        ],
        hardware=HardwareConfig(num_gpus=0),
        name="job-2-build-training-dataset",
        log_dir=params.layout.dataset_logs_dir.as_posix(),
    )
    return _job(
        [group],
        name=f"{expname}-job-2-build-training-dataset",
        role="build-training-dataset",
        dependencies=[predecessor],
    )


def build_rollout_jobs(
    params: RolloutConfig,
    cluster_config: dict[str, Any],
    expname: str,
    run_after: list[str] | None = None,
    *,
    completed_chunks: frozenset[int] = frozenset(),
) -> list[dict[str, Any]]:
    """Build rollout attempts plus analyzed and optional dataset outputs."""
    jobs: list[dict[str, Any]] = []
    terminal_attempts: list[dict[str, Any]] = []
    chunks = [chunk for chunk in range(params.num_chunks) if chunk not in completed_chunks]
    for group in _rollout_groups(params, chunks):
        dependencies: list[Any] | None = list(run_after or [])
        previous: dict[str, Any] | None = None
        for attempt in range(params.dependent_jobs + 1):
            if previous is not None:
                dependencies = [previous]
            if not group.judges:
                current = _build_attempt(
                    params,
                    cluster_config,
                    chunk_index=group.chunks[0],
                    attempt=attempt,
                    expname=expname,
                    dependencies=dependencies,
                )
            else:
                current = _build_group_attempt(
                    params,
                    cluster_config,
                    group=group,
                    attempt=attempt,
                    expname=expname,
                    dependencies=dependencies,
                )
            jobs.append(current)
            previous = current
        assert previous is not None
        terminal_attempts.append(previous)
    analysis = _build_analyze(
        params,
        expname=expname,
        dependencies=terminal_attempts or list(run_after or []),
        # A job of more than one group ends CANCELLED even when it succeeds, so its
        # analysis runs after any end; the analysis checks each chunk's completion.
        after_any_end=params.dependent_jobs > 0
        or any("groups" in attempt for attempt in terminal_attempts),
    )
    jobs.append(analysis)
    selection_job = _build_dataset_selection(params, analysis, expname=expname)
    if selection_job is not None:
        jobs.append(selection_job)
    return jobs


def rollout_operation(
    params: RolloutConfig,
    cluster: str,
    expname: str,
    run_after: list[str] | None = None,
    *,
    inspect_live_state: bool = False,
    filesystem: TargetFilesystem | None = None,
) -> list[dict[str, Any]]:
    """Plan one normalized native Gym rollout operation.

    Static plans retain every chunk. Live execution prunes chunks with complete
    artifacts; the analyze job revalidates their identity and content.
    """
    from nvflow.integrations.nemo_skills import portable_cluster_config

    cluster_config = portable_cluster_config()
    if inspect_live_state and filesystem is None:
        from nvflow.integrations.nemo_skills import load_target_config
        from nvflow.integrations.nemo_skills.filesystem import (
            NemoSkillsTargetFilesystem,
        )

        filesystem = NemoSkillsTargetFilesystem(load_target_config(cluster))
    completed_chunks = (
        _completed_chunks(params, filesystem)
        if inspect_live_state and filesystem is not None
        else frozenset()
    )
    jobs = build_rollout_jobs(
        params,
        cluster_config,
        expname,
        run_after,
        completed_chunks=completed_chunks,
    )
    model_paths = _managed_model_paths(params)
    for job in jobs:
        if job.get("role") == "collect-rollouts":
            job["_nvflow_managed_model_paths"] = model_paths

    console.status("Collecting rollouts with native NeMo Gym")
    console.detail(
        "Work",
        f"{params.num_chunks} chunks × {params.num_repeats} repeats; "
        f"{params.dependent_jobs + 1} attempt(s)/chunk",
    )
    if completed_chunks:
        console.detail(
            "Resume",
            f"{len(completed_chunks)}/{params.num_chunks} validated chunk(s) skipped",
        )
    groups = _rollout_groups(
        params, [chunk for chunk in range(params.num_chunks) if chunk not in completed_chunks]
    )
    if any(group.judges for group in groups):
        console.detail(
            "Judges",
            f"{sum(group.judges for group in groups)} shared by "
            f"{sum(len(group.chunks) for group in groups)} chunk(s) in {len(groups)} job(s)",
        )
    elif params.judge_servers is not None and (
        params.judge is None or not params.judge.nvflow_deployed
    ):
        # A hosted judge starts no server, and a Gym-deployed one runs inside each chunk's Gym.
        console.detail("Judges", "judge_servers ignored: NVFlow serves no judge here")
    console.detail("Output", params.output_dir)
    console.blank()
    return jobs


def rollout(
    config: dict[str, Any],
    cluster: str,
    expname: str,
    run_after: list[str] | None = None,
    *,
    enrich_module: str | None = None,
    report_module: str | None = None,
    inspect_live_state: bool = False,
    filesystem: TargetFilesystem | None = None,
) -> list[dict[str, Any]]:
    """Parse and plan one native rollout operation."""
    params = parse_rollout_config(
        config,
        enrich_module=enrich_module,
        report_module=report_module,
    )
    return rollout_operation(
        params,
        cluster,
        expname,
        run_after,
        inspect_live_state=inspect_live_state,
        filesystem=filesystem,
    )


__all__ = [
    "ModelEndpoint",
    "NativeRolloutConfigError",
    "RolloutConfig",
    "build_rollout_jobs",
    "parse_model_endpoint",
    "parse_rollout_config",
    "rollout",
    "rollout_operation",
]
