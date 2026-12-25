#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -euo pipefail
if [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/chunks ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/logs ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/state ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/analysis ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/rollouts.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/train.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/profile_selection_report.json ]; then
  echo "ERROR: legacy flat Gym artifacts exist under /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge; use a fresh output root for the job-oriented layout" >&2
  exit 1
fi
rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/completion.json
if [ ! -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json ] && { [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_failures.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json ]; }; then
  echo "ERROR: rollout artifacts exist without identity manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json; use a new output directory or remove the orphan artifacts" >&2
  exit 1
fi
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding prepare --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl --output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts/preprocessed_datasets/train.jsonl --manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --chunk-index 1 --num-chunks 2 --num-repeats 8 --rollout-config-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-rollout-config-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b --nvflow-settings-sha256 db1a193412b25ddb4a240c4f324f2815170bf8738868b23069060575956cb141 --gym-run-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_manifest.json
if python3 -c 'import json,sys;data=json.load(open(sys.argv[1]));raise SystemExit(data['"'"'selected_row_count'"'"'] != 0)' /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json; then
  mkdir -p /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs
  : > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_failures.jsonl
  PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json --behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl --manifest-behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-manifest-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b
  exit 0
fi
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json --behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl --manifest-behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-manifest-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b; then
    exit 0
  fi
  echo "WARNING: removing invalid completion marker /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json" >&2
  rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json
fi
export PATH=/opt/nemo_gym_venv/bin:$PATH
cd /opt/nemo-gym
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.runtime_binding --request eyJjb25maWdfcGF0aHMiOlsicmVzcG9uc2VzX2FwaV9tb2RlbHMvdmxsbV9tb2RlbC9jb25maWdzL3ZsbG1fbW9kZWwueWFtbCIsInJlc291cmNlc19zZXJ2ZXJzL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9jb25maWdzL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS55YW1sIl0sImFnZW50X25hbWUiOiJlcXVpdmFsZW5jZV9sbG1fanVkZ2Vfc2ltcGxlX2FnZW50Iiwib3V0cHV0X2NvbmZpZyI6Ii93b3Jrc3BhY2Uvb3V0cHV0cy9maW5hbmNlL2RlbW8vd29ya2Zsb3ctNS1ncnBvL3F3ZW4zXzRiL3N0ZXAtNS1jb2xsZWN0LXJvbGxvdXRzL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9qb2JzL2pvYi0wLWNvbGxlY3Qtcm9sbG91dHMvY2h1bmtzL2NodW5rLTEvb3V0cHV0cy9kYXRhc2V0X2NvbmZpZy55YW1sIiwib3V0cHV0X2JpbmRpbmciOiIvd29ya3NwYWNlL291dHB1dHMvZmluYW5jZS9kZW1vL3dvcmtmbG93LTUtZ3Jwby9xd2VuM180Yi9zdGVwLTUtY29sbGVjdC1yb2xsb3V0cy9lcXVpdmFsZW5jZV9sbG1fanVkZ2Uvam9icy9qb2ItMC1jb2xsZWN0LXJvbGxvdXRzL2NodW5rcy9jaHVuay0xL291dHB1dHMvZ3ltX2JpbmRpbmcuanNvbiIsImRhdGFzZXRzIjpbeyJuYW1lIjoibnZmbG93IiwidHlwZSI6InRyYWluIiwibGljZW5zZSI6IlRCRCIsImpzb25sX2ZwYXRoIjoiL3dvcmtzcGFjZS9vdXRwdXRzL2ZpbmFuY2UvZGVtby93b3JrZmxvdy01LWdycG8vcXdlbjNfNGIvc3RlcC01LWNvbGxlY3Qtcm9sbG91dHMvZXF1aXZhbGVuY2VfbGxtX2p1ZGdlL2pvYnMvam9iLTAtY29sbGVjdC1yb2xsb3V0cy9jaHVua3MvY2h1bmstMS9vdXRwdXRzL3JvbGxvdXRzL3ByZXByb2Nlc3NlZF9kYXRhc2V0cy90cmFpbi5qc29ubCJ9XSwianVkZ2VfbW9kZWxfbmFtZSI6Imp1ZGdlX21vZGVsIn0=
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl.gym-log ] || mv -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl.gym-log /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_failures.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_failures.jsonl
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
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt" "Policy vLLM" 300)
    POLICY_HOST=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt" "Policy vLLM host" 300)
    JUDGE_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-1-attempt-0-judge-0.txt" "Judge vLLM" 300)
    JUDGE_HOST=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_host_judge_job-0-collect-rollouts-group-1-attempt-0-judge-0.txt" "Judge vLLM host" 300)
else
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt" "Policy vLLM" 300)
    POLICY_HOST="${SLURM_MASTER_NODE_HET_GROUP_0:-localhost}"
    JUDGE_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-1-attempt-0-judge-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt" "Judge vLLM" 300)
    JUDGE_HOST="${SLURM_MASTER_NODE_HET_GROUP_1:-localhost}"
fi
NVFLOW_POLICY_URL="http://$POLICY_HOST:$POLICY_PORT/v1"
NVFLOW_JUDGE_URL="http://$JUDGE_HOST:$JUDGE_PORT/v1"
cd /opt/nemo-gym
NVFLOW_JUDGES_IN_USE="0"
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
  nvflow_judge_in_use 0 && nvflow_server_up "$NVFLOW_JUDGE_URL" && return 0
  return 1
}
nvflow_judges_exited() {
  nvflow_judge_in_use 0 && [ ! -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_exit_judge_job-0-collect-rollouts-group-1-attempt-0-judge-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" ] && return 1
  return 0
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
  if nvflow_judges_exited; then nvflow_signal USR1 "the judge exited; ending the job"; return 0; fi
  if [ -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" ]; then nvflow_signal USR2 "the policy exited; stopping this chunk"; return 0; fi
  return 1
}
nvflow_watch_servers() {
  trap 'kill "${nvflow_child:-}" 2>/dev/null; exit 0' TERM
  local polls=0 policy_misses=0 judge_misses=0
  local policy_seen= judge_seen=
  until [ -n "$policy_seen" ] && [ -n "$judge_seen" ]; do
    kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null || return 0
    if nvflow_servers_exited; then return 0; fi
    [ -n "$policy_seen" ] || ! nvflow_server_up "$NVFLOW_POLICY_URL" || policy_seen=1
    [ -n "$judge_seen" ] || ! nvflow_judge_up || judge_seen=1
    [ -n "$policy_seen" ] && [ -n "$judge_seen" ] || nvflow_pause 15
  done
  while nvflow_pause 15 && kill -0 "$NVFLOW_SCRIPT_PID" 2>/dev/null; do
    if nvflow_servers_exited; then return 0; fi
    polls=$((polls + 1))
    [ $((polls % 8)) -eq 0 ] || continue
    if nvflow_server_up "$NVFLOW_POLICY_URL"; then policy_misses=0; else policy_misses=$((policy_misses + 1)); echo "[nvflow] Health check failed ($policy_misses/5): the policy" >&2; fi
    if nvflow_judge_up; then judge_misses=0; else judge_misses=$((judge_misses + 1)); echo "[nvflow] Health check failed ($judge_misses/5): the judge" >&2; fi
    if [ "$judge_misses" -ge 5 ]; then nvflow_signal USR1 "the judge stopped answering; ending the job"; return 0; fi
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
  NVFLOW_ROWS_BEFORE=$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl)
  set +e
  python3 -c 'import os, signal, sys; [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGINT, signal.SIGQUIT)]; os.execvp(sys.argv[1], sys.argv[1:])' gym eval run --config responses_api_models/vllm_model/configs/vllm_model.yaml --config resources_servers/equivalence_llm_judge/configs/equivalence_llm_judge.yaml --config /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/dataset_config.yaml --agent equivalence_llm_judge_simple_agent --split train --output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --num-repeats 8 --resume --no-health-check --disable-aggregation --concurrency 64 '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_prompt_template_fpath="/nemo_run/code/projects/finance/prompts/finance_openqa_judge.txt"' '+head_server.host="127.0.0.1"' "+head_server.port=${NVFLOW_ROLLOUT_HEAD_PORT}" '+judge_model.responses_api_models.vllm_model.api_key="EMPTY"' "+judge_model.responses_api_models.vllm_model.base_url=${NVFLOW_JUDGE_URL}" +judge_model.responses_api_models.vllm_model.endpoint_connection_retries=null '+judge_model.responses_api_models.vllm_model.entrypoint="app.py"' '+judge_model.responses_api_models.vllm_model.model="/hf_models/openai/gpt-oss-120b"' +judge_model.responses_api_models.vllm_model.return_token_id_information=false +judge_model.responses_api_models.vllm_model.route_around_failing_endpoints=true +judge_model.responses_api_models.vllm_model.uses_reasoning_parser=true +num_repeats_add_seed=true '+policy_api_key="EMPTY"' "+policy_base_url=${NVFLOW_POLICY_URL}" +policy_model.responses_api_models.vllm_model.uses_reasoning_parser=true '+policy_model_name="/hf_models/Qwen/Qwen3-4B"' +reuse_existing_data_preparation=true +route_failures_to_sidecar=true +skip_venv_if_present=true +upload_rollouts=false &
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
  if [ "$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl)" -ne "$NVFLOW_ROWS_BEFORE" ] || [ "$NVFLOW_GYM_ATTEMPT" -ge 3 ]; then
    nvflow_stop_watch
    exit "$NVFLOW_GYM_STATUS"
  fi
  NVFLOW_GYM_ATTEMPT=$((NVFLOW_GYM_ATTEMPT + 1))
  echo "WARNING: NeMo Gym exited with status $NVFLOW_GYM_STATUS before collecting a rollout; starting it again (attempt $NVFLOW_GYM_ATTEMPT of 3)" >&2
  sleep "${NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}"
done
nvflow_stop_watch
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.select_rollouts --rollouts /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --gym-log /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl.gym-log
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json --behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl --manifest-behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-manifest-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b
