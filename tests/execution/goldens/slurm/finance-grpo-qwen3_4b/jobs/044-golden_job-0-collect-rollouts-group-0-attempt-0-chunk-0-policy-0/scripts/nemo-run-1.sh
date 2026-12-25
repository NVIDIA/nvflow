#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -euo pipefail
if [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/chunks ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/logs ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/state ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/analysis ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/rollouts.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/train.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/profile_selection_report.json ]; then
  echo "ERROR: legacy flat Gym artifacts exist under /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench; use a fresh output root for the job-oriented layout" >&2
  exit 1
fi
:
if [ ! -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json ] && { [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json ]; }; then
  echo "ERROR: rollout artifacts exist without identity manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json; use a new output directory or remove the orphan artifacts" >&2
  exit 1
fi
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding prepare --source /workspace/outputs/finance/demo/workflow-1-baseline-eval/step-1-eval-data/financebench/eval.jsonl --output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts/preprocessed_datasets/train.jsonl --manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --chunk-index 0 --num-chunks 1 --num-repeats 5 --rollout-config-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --accept-rollout-config-sha256 1823657bf7afa8eb6a73e9cf19c3e72b2ee5b02c37a6e7687554cfb13937d01e --nvflow-settings-sha256 6b3ddc52bac8364f713612974520c0439a5ebbff7038daceff420c239dd4116c --gym-run-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_manifest.json
if python3 -c 'import json,sys;data=json.load(open(sys.argv[1]));raise SystemExit(data['"'"'selected_row_count'"'"'] != 0)' /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json; then
  mkdir -p /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs
  : > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl
: > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl
  PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-1-baseline-eval/step-1-eval-data/financebench/eval.jsonl --manifest-behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --accept-manifest-behavior-sha256 1823657bf7afa8eb6a73e9cf19c3e72b2ee5b02c37a6e7687554cfb13937d01e
  exit 0
fi
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --accept-behavior-sha256 1823657bf7afa8eb6a73e9cf19c3e72b2ee5b02c37a6e7687554cfb13937d01e --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-1-baseline-eval/step-1-eval-data/financebench/eval.jsonl --manifest-behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --accept-manifest-behavior-sha256 1823657bf7afa8eb6a73e9cf19c3e72b2ee5b02c37a6e7687554cfb13937d01e; then
    exit 0
  fi
  echo "WARNING: removing invalid completion marker /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json" >&2
  rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json
fi
export PATH=/opt/nemo_gym_venv/bin:$PATH
cd /opt/nemo-gym
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.runtime_binding --request eyJjb25maWdfcGF0aHMiOlsicmVzcG9uc2VzX2FwaV9tb2RlbHMvdmxsbV9tb2RlbC9jb25maWdzL3ZsbG1fbW9kZWwueWFtbCIsInJlc291cmNlc19zZXJ2ZXJzL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9jb25maWdzL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS55YW1sIl0sImFnZW50X25hbWUiOiJlcXVpdmFsZW5jZV9sbG1fanVkZ2Vfc2ltcGxlX2FnZW50Iiwib3V0cHV0X2NvbmZpZyI6Ii93b3Jrc3BhY2Uvb3V0cHV0cy9maW5hbmNlL2RlbW8vd29ya2Zsb3ctNS1ncnBvL3F3ZW4zXzRiL3N0ZXAtOS1ldmFsL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9zdGVwLTEwL2NvbGxlY3Qtcm9sbG91dHMvZmluYW5jZWJlbmNoL2pvYnMvam9iLTAtY29sbGVjdC1yb2xsb3V0cy9jaHVua3MvY2h1bmstMC9vdXRwdXRzL2RhdGFzZXRfY29uZmlnLnlhbWwiLCJvdXRwdXRfYmluZGluZyI6Ii93b3Jrc3BhY2Uvb3V0cHV0cy9maW5hbmNlL2RlbW8vd29ya2Zsb3ctNS1ncnBvL3F3ZW4zXzRiL3N0ZXAtOS1ldmFsL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9zdGVwLTEwL2NvbGxlY3Qtcm9sbG91dHMvZmluYW5jZWJlbmNoL2pvYnMvam9iLTAtY29sbGVjdC1yb2xsb3V0cy9jaHVua3MvY2h1bmstMC9vdXRwdXRzL2d5bV9iaW5kaW5nLmpzb24iLCJkYXRhc2V0cyI6W3sibmFtZSI6Im52ZmxvdyIsInR5cGUiOiJ0cmFpbiIsImxpY2Vuc2UiOiJUQkQiLCJqc29ubF9mcGF0aCI6Ii93b3Jrc3BhY2Uvb3V0cHV0cy9maW5hbmNlL2RlbW8vd29ya2Zsb3ctNS1ncnBvL3F3ZW4zXzRiL3N0ZXAtOS1ldmFsL2VxdWl2YWxlbmNlX2xsbV9qdWRnZS9zdGVwLTEwL2NvbGxlY3Qtcm9sbG91dHMvZmluYW5jZWJlbmNoL2pvYnMvam9iLTAtY29sbGVjdC1yb2xsb3V0cy9jaHVua3MvY2h1bmstMC9vdXRwdXRzL3JvbGxvdXRzL3ByZXByb2Nlc3NlZF9kYXRhc2V0cy90cmFpbi5qc29ubCJ9XSwianVkZ2VfbW9kZWxfbmFtZSI6Imp1ZGdlX21vZGVsIn0=
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl.gym-log ] || mv -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl.gym-log /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl
[ ! -e /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl ] || PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding repair --jsonl /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl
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
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt" "Policy vLLM" 300)
    POLICY_HOST=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt" "Policy vLLM host" 300)
    JUDGE_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt" "Judge vLLM" 300)
    JUDGE_HOST=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt" "Judge vLLM host" 300)
else
    POLICY_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt" "Policy vLLM" 300)
    POLICY_HOST="${SLURM_MASTER_NODE_HET_GROUP_0:-localhost}"
    JUDGE_PORT=$(read_port_file "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt" "Judge vLLM" 300)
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
  nvflow_judge_in_use 0 && [ ! -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" ] && return 1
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
  if [ -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" ]; then nvflow_signal USR2 "the policy exited; stopping this chunk"; return 0; fi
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
  NVFLOW_ROWS_BEFORE=$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl)
  set +e
  python3 -c 'import os, signal, sys; [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGINT, signal.SIGQUIT)]; os.execvp(sys.argv[1], sys.argv[1:])' gym eval run --config responses_api_models/vllm_model/configs/vllm_model.yaml --config resources_servers/equivalence_llm_judge/configs/equivalence_llm_judge.yaml --config /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/dataset_config.yaml --agent equivalence_llm_judge_simple_agent --split train --output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --num-repeats 5 --resume --no-health-check --concurrency 16 +equivalence_llm_judge.resources_servers.equivalence_llm_judge.check_twice_swap=false '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_equal_label="[[2]]"' '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_not_equal_label="[[0]]"' '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_prompt_template_fpath="/nemo_run/code/projects/finance/workflows/eval/prompts/judge_user.txt"' +equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_responses_create_params.max_output_tokens=8192 '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_responses_create_params.reasoning.effort="high"' '+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_system_message="Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. You will be given a reference answer and the assistant'"'"'s answer. Begin your evaluation by comparing the assistant'"'"'s answer with the reference answer. Identify and correct any mistakes. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 0 to 2 by strictly following this format: [[rating]], for example: The rating is: [[1]], or: My rating is [[0]].\n\nNote! The answers have to answer the question correctly, but they do not have to be identical, or equally detailed, or equally helpful! You are only measuring equality of correctness, not completeness. Be forgiving of rounding errors, as long as they are not essential, as well as over/under explaining.\n\nYou should provide a 0 rating when the answer does not match the reference.\nYou should provide a 1 rating when the answer is partially correct.\nYou should provide a 2 rating when the answer is correct.\n\nFor example, if the reference answer is \"It cost $5B annually\" and the assistant answer is \"It cost $5 billion per year\", the rating should be 2.\nIf the assistant answer is \"It cost $5\", the rating should be 1.\nIf the assistant answer is \"It cost $4 million per month\", the rating should be 0.\n\nFor example, if the reference answer is a list of most major locations on Earth and the assistant replies concisely '"'"'Globally'"'"', the rating should be 2.\nIf the assistant replies '"'"'A variety of places worldwide'"'"', the rating should be 1.\nIf the assistant replies '"'"'In Europe'"'"', the rating should be 0.\n\nFor example, if the question is \"What was his salary?\" and the reference answer is \"We can see that by adding the various components in table 3, we get that 3K + 7.5K equals a total salary of 10.5K annually\", and the assistant'"'"'s answer is \"10,500\", the rating should be 2.\nIf the assistant'"'"'s answer is \"10.5K. This salary reflects an excellent compensation given the low cost of living in the area\", the rating should still be 2.\nIf the assistant'"'"'s answer is \"the answer can be found in table 3 by adding 3K + 7.5K\", the rating should be 1.\nIf the assistant'"'"'s answer is \"7.5K\", the rating should be 0.\n"' +equivalence_llm_judge.resources_servers.equivalence_llm_judge.response_extract_regex=null +equivalence_llm_judge.resources_servers.equivalence_llm_judge.use_per_record_regex=false '+head_server.host="127.0.0.1"' "+head_server.port=${NVFLOW_ROLLOUT_HEAD_PORT}" '+judge_model.responses_api_models.vllm_model.api_key="EMPTY"' "+judge_model.responses_api_models.vllm_model.base_url=${NVFLOW_JUDGE_URL}" +judge_model.responses_api_models.vllm_model.endpoint_connection_retries=null '+judge_model.responses_api_models.vllm_model.entrypoint="app.py"' '+judge_model.responses_api_models.vllm_model.model="/hf_models/openai/gpt-oss-120b"' +judge_model.responses_api_models.vllm_model.return_token_id_information=false +judge_model.responses_api_models.vllm_model.route_around_failing_endpoints=true +judge_model.responses_api_models.vllm_model.uses_reasoning_parser=true +num_repeats_add_seed=true '+policy_api_key="EMPTY"' "+policy_base_url=${NVFLOW_POLICY_URL}" +policy_model.responses_api_models.vllm_model.chat_template_kwargs.enable_thinking=true +policy_model.responses_api_models.vllm_model.uses_reasoning_parser=true '+policy_model_name="/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge/grpo-qwen3-4b-16g-tp2-cp1-seq32k/hf_models/step_10"' +responses_create_params.max_output_tokens=16384 +responses_create_params.temperature=0.6 +responses_create_params.top_p=0.95 +reuse_existing_data_preparation=true +route_failures_to_sidecar=true +skip_venv_if_present=true +upload_rollouts=false &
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
  if [ "$(nvflow_rows /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl)" -ne "$NVFLOW_ROWS_BEFORE" ] || [ "$NVFLOW_GYM_ATTEMPT" -ge 3 ]; then
    nvflow_stop_watch
    exit "$NVFLOW_GYM_STATUS"
  fi
  NVFLOW_GYM_ATTEMPT=$((NVFLOW_GYM_ATTEMPT + 1))
  echo "WARNING: NeMo Gym exited with status $NVFLOW_GYM_STATUS before collecting a rollout; starting it again (attempt $NVFLOW_GYM_ATTEMPT of 3)" >&2
  sleep "${NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}"
done
nvflow_stop_watch
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.select_rollouts --rollouts /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --gym-log /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl.gym-log
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-9-eval/equivalence_llm_judge/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-1-baseline-eval/step-1-eval-data/financebench/eval.jsonl --manifest-behavior-sha256 d0ebca038859115b4f95fe29aa5866a97e8ee1240c97d8a284364cf432873443 --accept-manifest-behavior-sha256 1823657bf7afa8eb6a73e9cf19c3e72b2ee5b02c37a6e7687554cfb13937d01e
