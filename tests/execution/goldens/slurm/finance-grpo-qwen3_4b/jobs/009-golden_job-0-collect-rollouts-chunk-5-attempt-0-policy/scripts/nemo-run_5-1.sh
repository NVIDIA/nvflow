#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -euo pipefail
if [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/chunks ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/logs ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/state ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/analysis ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/rollouts.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/train.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/profile_selection_report.json ]; then
  echo "ERROR: legacy flat Gym artifacts exist under /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym; use a fresh output root for the job-oriented layout" >&2
  exit 1
fi
:
if [ ! -f /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json ] && { [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_failures.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json ]; }; then
  echo "ERROR: rollout artifacts exist without identity manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json; use a new output directory or remove the orphan artifacts" >&2
  exit 1
fi
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding prepare --source /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/.responses_api_input.jsonl --output /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts/preprocessed_datasets/train.jsonl --manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json --chunk-index 5 --num-chunks 8 --num-repeats 1 --rollout-config-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-rollout-config-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9 --nvflow-settings-sha256 81c96b76650e7e579d93e977824ccdae2a6f2eaef3ae0229dcfe0aff4d55079a --gym-run-manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_manifest.json
if python3 -c 'import json,sys;data=json.load(open(sys.argv[1]));raise SystemExit(data['"'"'selected_row_count'"'"'] != 0)' /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json; then
  mkdir -p /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs
  : > /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_failures.jsonl
  PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json --behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/.responses_api_input.jsonl --manifest-behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-manifest-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9
  exit 0
fi
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json --behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/.responses_api_input.jsonl --manifest-behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-manifest-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9; then
    exit 0
  fi
  echo "WARNING: removing invalid completion marker /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json" >&2
  rm -f /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json
fi
true
cd /opt/nemo-gym
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.runtime_binding --request eyJjb25maWdfcGF0aHMiOlsicmVzcG9uc2VzX2FwaV9tb2RlbHMvdmxsbV9tb2RlbC9jb25maWdzL3ZsbG1fbW9kZWwueWFtbCIsInt7TlZGTE9XX0NPREVfUk9PVH19L252Zmxvdy9pbnRlZ3JhdGlvbnMvbmVtb19neW0vY29uZmlncy9mb3JtYXRfdmVyaWZpY2F0aW9uLnlhbWwiXSwiYWdlbnRfbmFtZSI6InNkZ19mb3JtYXRfdmVyaWZpY2F0aW9uX3NpbXBsZV9hZ2VudCIsIm91dHB1dF9jb25maWciOiIvd29ya3NwYWNlL291dHB1dHMvZmluYW5jZS9kZW1vL3dvcmtmbG93LTUtZ3Jwby9zdGVwLTAtdmFsaWRhdGUtcXVlc3Rpb25zL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9waGFzZTJfbGxtL2d5bS9qb2JzL2pvYi0wLWNvbGxlY3Qtcm9sbG91dHMvY2h1bmtzL2NodW5rLTUvb3V0cHV0cy9kYXRhc2V0X2NvbmZpZy55YW1sIiwib3V0cHV0X2JpbmRpbmciOiIvd29ya3NwYWNlL291dHB1dHMvZmluYW5jZS9kZW1vL3dvcmtmbG93LTUtZ3Jwby9zdGVwLTAtdmFsaWRhdGUtcXVlc3Rpb25zL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9waGFzZTJfbGxtL2d5bS9qb2JzL2pvYi0wLWNvbGxlY3Qtcm9sbG91dHMvY2h1bmtzL2NodW5rLTUvb3V0cHV0cy9neW1fYmluZGluZy5qc29uIiwiZGF0YXNldHMiOlt7Im5hbWUiOiJudmZsb3ciLCJ0eXBlIjoidHJhaW4iLCJsaWNlbnNlIjoiVEJEIiwianNvbmxfZnBhdGgiOiIvd29ya3NwYWNlL291dHB1dHMvZmluYW5jZS9kZW1vL3dvcmtmbG93LTUtZ3Jwby9zdGVwLTAtdmFsaWRhdGUtcXVlc3Rpb25zL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9waGFzZTJfbGxtL2d5bS9qb2JzL2pvYi0wLWNvbGxlY3Qtcm9sbG91dHMvY2h1bmtzL2NodW5rLTUvb3V0cHV0cy9yb2xsb3V0cy9wcmVwcm9jZXNzZWRfZGF0YXNldHMvdHJhaW4uanNvbmwifV0sImp1ZGdlX21vZGVsX25hbWUiOiJwb2xpY3lfbW9kZWwifQ==
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl.gym-log ] || mv -f /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl.gym-log /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_failures.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_failures.jsonl
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

read_port_file() {
    local path="$1" name="$2" timeout="${3:-120}"
    local elapsed=0
    while [ ! -f "$path" ]; do
        sleep 1
        elapsed=$((elapsed + 1))
        if [ $elapsed -ge $timeout ]; then
            echo "ERROR: $name port file not found after ${timeout}s: $path" >&2
            exit 1
        fi
    done
    cat "$path"
}

if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt" "Policy vLLM" 300)
    POLICY_HOST=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt" "Policy vLLM host" 300)
else
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-chunk-5-attempt-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt" "Policy vLLM" 300)
    POLICY_HOST="${SLURM_MASTER_NODE:-127.0.0.1}"
fi
NVFLOW_POLICY_URL="http://$POLICY_HOST:$POLICY_PORT/v1"
cd /opt/nemo-gym
NVFLOW_JUDGES_IN_USE=""
nvflow_server_up() {
  curl -sf --noproxy '*' --max-time 60 "${1%/v1}/health" >/dev/null 2>&1 &
  nvflow_child=$!
  wait "$nvflow_child"
}
nvflow_judge_in_use() {
  case " $NVFLOW_JUDGES_IN_USE " in *" $1 "*) return 0 ;; esac
  return 1
}
nvflow_judge_up() {
  return 1
}
nvflow_pause() {
  sleep "$1" &
  nvflow_child=$!
  wait "$nvflow_child"
}
nvflow_signal() {
  echo "[nvflow] $2" >&2
  kill -"$1" "$NVFLOW_SCRIPT_PID" 2>/dev/null || true
}
nvflow_servers_exited() {
  return 1
}
nvflow_watch_servers() {
  trap 'kill "${nvflow_child:-}" 2>/dev/null; exit 0' TERM
  local polls=0 policy_misses=0 judge_misses=0
  local policy_seen= judge_seen=1
  until [ -n "$policy_seen" ] && [ -n "$judge_seen" ]; do
    kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null || return 0
    if nvflow_servers_exited; then return 0; fi
    [ -n "$policy_seen" ] || ! nvflow_server_up "$NVFLOW_POLICY_URL" || policy_seen=1
    [ -n "$policy_seen" ] && [ -n "$judge_seen" ] || nvflow_pause 15
  done
  while nvflow_pause 15 && kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null; do
    if nvflow_servers_exited; then return 0; fi
    polls=$((polls + 1))
    [ $((polls % 8)) -eq 0 ] || continue
    if nvflow_server_up "$NVFLOW_POLICY_URL"; then policy_misses=0; else policy_misses=$((policy_misses + 1)); echo "[nvflow] Health check failed ($policy_misses/5): the policy" >&2; fi
    if [ "$policy_misses" -ge 5 ]; then nvflow_signal USR2 "the policy stopped answering; stopping this chunk"; return 0; fi
  done
}
nvflow_stop_watch() {
  trap '' USR1 USR2
  kill "$NVFLOW_WATCH_PID" 2>/dev/null || true
  wait "$NVFLOW_WATCH_PID" 2>/dev/null || true
  trap - USR1 USR2
}
nvflow_stop() {
  NVFLOW_STOP_STATUS=$1
  if [ -n "$NVFLOW_GYM_PID" ] && kill -0 "$NVFLOW_GYM_PID" 2>/dev/null; then
    echo "[nvflow] Stopping NeMo Gym" >&2
    kill -TERM "$NVFLOW_GYM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$NVFLOW_GYM_PID" 2>/dev/null || break; sleep 1; done
    ! kill -0 "$NVFLOW_GYM_PID" 2>/dev/null || kill -KILL "$NVFLOW_GYM_PID" 2>/dev/null || true
    exit "$1"
  fi
}
NVFLOW_GYM_PID="" NVFLOW_STOP_STATUS=""
# This shell's PID, which $$ isn't in a subshell; bash 3 has no $BASHPID.
NVFLOW_SCRIPT_PID=$(exec sh -c 'echo "$PPID"')
trap 'nvflow_stop 91' USR1
trap 'nvflow_stop 92' USR2
trap 'NVFLOW_STOP_STATUS=130' INT
nvflow_watch_servers &
NVFLOW_WATCH_PID=$!
nvflow_rows() { if [ -f "$1" ]; then wc -l < "$1" | tr -d ' '; else echo 0; fi; }
NVFLOW_GYM_ATTEMPT=1
while :; do
  [ -z "$NVFLOW_STOP_STATUS" ] || { nvflow_stop_watch; exit "$NVFLOW_STOP_STATUS"; }
  NVFLOW_ROLLOUT_HEAD_PORT=$(find_free_port)
  NVFLOW_ROWS_BEFORE=$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl)
  set +e
  python3 -c 'import os, signal, sys; [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGINT, signal.SIGQUIT)]; os.execvp(sys.argv[1], sys.argv[1:])' gym eval run --config responses_api_models/vllm_model/configs/vllm_model.yaml --config '/nemo_run/code/nvflow/integrations/nemo_gym/configs/format_verification.yaml' --config /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/dataset_config.yaml --agent sdg_format_verification_simple_agent --split train --output /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --num-repeats 1 --resume --no-health-check --disable-aggregation --concurrency 2048 '+head_server.host="127.0.0.1"' "+head_server.port=${NVFLOW_ROLLOUT_HEAD_PORT}" +num_repeats_add_seed=true '+policy_api_key="EMPTY"' "+policy_base_url=${NVFLOW_POLICY_URL}" '+policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort="high"' +policy_model.responses_api_models.vllm_model.extra_body.min_p=0.0 +policy_model.responses_api_models.vllm_model.extra_body.repetition_penalty=1.0 +policy_model.responses_api_models.vllm_model.extra_body.top_k=-1 +policy_model.responses_api_models.vllm_model.uses_reasoning_parser=true '+policy_model_name="/hf_models/openai/gpt-oss-120b"' +responses_create_params.max_output_tokens=8192 +responses_create_params.temperature=0.0 +responses_create_params.top_p=0.95 +reuse_existing_data_preparation=true +route_failures_to_sidecar=true +skip_venv_if_present=true +upload_rollouts=false &
  NVFLOW_GYM_PID=$!
  # A stop that came while Gym was starting, which found no Gym to stop.
  [ -z "$NVFLOW_STOP_STATUS" ] || nvflow_stop "$NVFLOW_STOP_STATUS"
  wait "$NVFLOW_GYM_PID"
  NVFLOW_GYM_STATUS=$?
  if [ -n "$NVFLOW_STOP_STATUS" ] && [ "$NVFLOW_GYM_STATUS" -gt 128 ]; then
    # The stop interrupted the wait; Gym's own status decides.
    wait "$NVFLOW_GYM_PID" 2>/dev/null
    NVFLOW_WAITED=$?
    [ "$NVFLOW_WAITED" -eq 127 ] || NVFLOW_GYM_STATUS=$NVFLOW_WAITED
  fi
  NVFLOW_GYM_PID=""
  set -e
  if [ "$NVFLOW_GYM_STATUS" -eq 0 ]; then
    break
  fi
  [ -z "$NVFLOW_STOP_STATUS" ] || { nvflow_stop_watch; exit "$NVFLOW_STOP_STATUS"; }
  if [ "$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl)" -ne "$NVFLOW_ROWS_BEFORE" ] || [ "$NVFLOW_GYM_ATTEMPT" -ge 3 ]; then
    nvflow_stop_watch
    exit "$NVFLOW_GYM_STATUS"
  fi
  NVFLOW_GYM_ATTEMPT=$((NVFLOW_GYM_ATTEMPT + 1))
  echo "WARNING: NeMo Gym exited with status $NVFLOW_GYM_STATUS before collecting a rollout; starting it again (attempt $NVFLOW_GYM_ATTEMPT of 3)" >&2
  sleep "${NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}"
done
nvflow_stop_watch
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.select_rollouts --rollouts /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --gym-log /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl.gym-log
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json --behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/.responses_api_input.jsonl --manifest-behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-manifest-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9
