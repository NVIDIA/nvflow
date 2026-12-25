#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -euo pipefail
if [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/chunks ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/logs ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/state ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/analysis ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/rollouts.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/train.jsonl.done ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/profile_selection_report.json ]; then
  echo "ERROR: legacy flat Gym artifacts exist under /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers; use a fresh output root for the job-oriented layout" >&2
  exit 1
fi
rm -f /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/profiled.jsonl /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/train.jsonl /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-2-build-training-dataset/selection_report.json /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-2-build-training-dataset/completion.json /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-2-build-training-dataset/diagnostics/unprofiled_samples.jsonl

if [ -f /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/completion.json --behavior-sha256 47c9e8f5f99fcffcd7f600a780551f62fe3fb1dd2f7f70b775e9c167f2e2d4f8 --accept-behavior-sha256 c6b8481eb00be303bf455d10df5b3d68888120bcf22f5f406b4bdff5fd1d5d82 --shard-manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/.responses_api_input.jsonl --manifest-behavior-sha256 f8b3e4d61886f9891e6ce68d8f8f38fb192631e59fc93739bd7c97c45cb1bfca --accept-manifest-behavior-sha256 c93203207bbf8b62decc0845b4a985711c1804fde44f71ad791911c712cbae50 --artifact agent_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_agent_metrics.json --artifact aggregate_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_aggregate_metrics.json --artifact failures=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_failures.jsonl --artifact nvflow_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/analysis/nvflow_metrics.json --artifact quality_summary=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/quality_summary.json --artifact repeat_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_repeat_level_metrics.json --artifact reward_profiles=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_reward_profiling.jsonl --artifact rollout_verdicts=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollout_verdicts.jsonl; then
    exit 0
  else
    echo "WARNING: rebuilding invalid root rollout completion evidence" >&2
    rm -f /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/completion.json
  fi
fi
if [ ! -f /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json ] && { [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl ] || [ -e /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json ]; }; then
  echo "ERROR: rollout artifacts exist without identity manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json; use a new output directory or remove the orphan artifacts" >&2
  exit 1
fi
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding prepare --source /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/.responses_api_input.jsonl --output /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts/preprocessed_datasets/train.jsonl --manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --chunk-index 0 --num-chunks 1 --num-repeats 5 --rollout-config-sha256 f8b3e4d61886f9891e6ce68d8f8f38fb192631e59fc93739bd7c97c45cb1bfca --accept-rollout-config-sha256 c93203207bbf8b62decc0845b4a985711c1804fde44f71ad791911c712cbae50 --nvflow-settings-sha256 c34a9e6d7a08ce3e004c26acbc765c1a5ece2a27cce2812b4d9a9165e9ed14a1 --gym-run-manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_manifest.json
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 f8b3e4d61886f9891e6ce68d8f8f38fb192631e59fc93739bd7c97c45cb1bfca --accept-behavior-sha256 c93203207bbf8b62decc0845b4a985711c1804fde44f71ad791911c712cbae50 --shard-manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/.responses_api_input.jsonl --manifest-behavior-sha256 f8b3e4d61886f9891e6ce68d8f8f38fb192631e59fc93739bd7c97c45cb1bfca --accept-manifest-behavior-sha256 c93203207bbf8b62decc0845b4a985711c1804fde44f71ad791911c712cbae50
mkdir -p /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs   /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/logs
_tmp=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl.tmp.$$
rm -f "$_tmp"
trap 'rm -f "$_tmp"' EXIT
cat /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl > "$_tmp"
mv -f "$_tmp" /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl
trap - EXIT
_tmp=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_failures.jsonl.tmp.$$
rm -f "$_tmp"
trap 'rm -f "$_tmp"' EXIT
cat /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_failures.jsonl > "$_tmp"
mv -f "$_tmp" /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_failures.jsonl
trap - EXIT
if [ -s /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_aggregate_metrics.json ]; then
  _tmp=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl.tmp.$$
rm -f "$_tmp"
trap 'rm -f "$_tmp"' EXIT
cat /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl > "$_tmp"
mv -f "$_tmp" /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl
trap - EXIT
  _tmp=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_aggregate_metrics.json.tmp.$$
rm -f "$_tmp"
trap 'rm -f "$_tmp"' EXIT
cat /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_aggregate_metrics.json > "$_tmp"
mv -f "$_tmp" /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_aggregate_metrics.json
trap - EXIT
else
  _tmp=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl.tmp.$$
rm -f "$_tmp"
trap 'rm -f "$_tmp"' EXIT
cat /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl > "$_tmp"
mv -f "$_tmp" /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl
trap - EXIT
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

stop_background_process() {
    local pid="$1" name="${2:-background process}"
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null || true
        return 0
    fi
    kill -INT "$pid" 2>/dev/null || true
    for _shutdown_attempt in $(seq 1 12); do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid" 2>/dev/null || true
            return 0
        fi
        sleep 5
    done
    echo "WARNING: $name ignored SIGINT; sending SIGTERM" >&2
    kill -TERM "$pid" 2>/dev/null || true
    sleep 5
    if kill -0 "$pid" 2>/dev/null; then
        echo "WARNING: $name ignored SIGTERM; sending SIGKILL" >&2
        kill -KILL "$pid" 2>/dev/null || true
    fi
}

aggregate_env_pid=""
cleanup_aggregate_env() {
  if [ -n "$aggregate_env_pid" ]; then
    stop_background_process "$aggregate_env_pid" "Gym aggregation environment"
  fi
}
trap cleanup_aggregate_env EXIT
aggregate_env_ready=false
for aggregate_env_attempt in $(seq 1 3); do
  NVFLOW_AGGREGATE_HEAD_PORT=$(find_free_port)
  export NVFLOW_AGGREGATE_HEAD_PORT
  (
    trap - INT TERM
    exec gym env start --config responses_api_models/vllm_model/configs/vllm_model.yaml --config '/nemo_run/code/nvflow/integrations/nemo_gym/configs/format_verification.yaml' --config /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/dataset_config.yaml '+head_server.host="127.0.0.1"' "+head_server.port=${NVFLOW_AGGREGATE_HEAD_PORT}" +model_endpoint_readiness_timeout_seconds=0 '+policy_api_key="EMPTY"' '+policy_base_url="http://127.0.0.1:1/v1"' '+policy_model_name="/hf_models/Qwen/Qwen3-235B-A22B-Instruct-2507"' +skip_venv_if_present=true
  ) > /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/logs/aggregate-environment.log 2>&1 &
  aggregate_env_pid=$!
  for _poll in $(seq 1 600); do
    if grep -Eq 'All [0-9]+ / [0-9]+ servers ready!' /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/logs/aggregate-environment.log; then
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
    echo "ERROR: Gym aggregation environment was not ready after 600s; see /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/logs/aggregate-environment.log" >&2
    exit 1
  fi
  if [ "$aggregate_env_attempt" -ge 3 ]; then
    echo "ERROR: Gym aggregation environment exited during startup; see /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/logs/aggregate-environment.log" >&2
    exit 1
  fi
  echo "WARNING: Gym aggregation environment exited during startup; starting it again (attempt $((aggregate_env_attempt + 1)) of 3)" >&2
  sleep "${NVFLOW_GYM_RETRY_DELAY:-$((RANDOM % 20 + 5))}"
done
gym eval aggregate --config responses_api_models/vllm_model/configs/vllm_model.yaml --config '/nemo_run/code/nvflow/integrations/nemo_gym/configs/format_verification.yaml' --config /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/dataset_config.yaml --input-glob /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --output /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --no-health-check '+head_server.host="127.0.0.1"' "+head_server.port=${NVFLOW_AGGREGATE_HEAD_PORT}" +merge_shards=false +model_endpoint_readiness_timeout_seconds=0 '+policy_api_key="EMPTY"' '+policy_base_url="http://127.0.0.1:1/v1"' '+policy_model_name="/hf_models/Qwen/Qwen3-235B-A22B-Instruct-2507"' +skip_venv_if_present=true
cleanup_aggregate_env
trap - EXIT
fi
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.stages.sdg.document_grounded.enrich_rollouts_evaluate /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/.responses_api_input.jsonl /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --expected-repeats 5
gym eval profile --inputs /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl --rollouts /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl
gym eval health-check /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs --rollouts-file rollouts.jsonl
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.nvflow_metrics --gym-metrics /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_aggregate_metrics.json --rollouts /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --output /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/analysis/nvflow_metrics.json


PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding complete --materialized-inputs /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/completion.json --behavior-sha256 47c9e8f5f99fcffcd7f600a780551f62fe3fb1dd2f7f70b775e9c167f2e2d4f8 --shard-manifest /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/.responses_api_input.jsonl --manifest-behavior-sha256 f8b3e4d61886f9891e6ce68d8f8f38fb192631e59fc93739bd7c97c45cb1bfca --accept-manifest-behavior-sha256 c93203207bbf8b62decc0845b4a985711c1804fde44f71ad791911c712cbae50 --artifact agent_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_agent_metrics.json --artifact aggregate_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_aggregate_metrics.json --artifact failures=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_failures.jsonl --artifact nvflow_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/analysis/nvflow_metrics.json --artifact quality_summary=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/quality_summary.json --artifact repeat_metrics=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_repeat_level_metrics.json --artifact reward_profiles=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts_reward_profiling.jsonl --artifact rollout_verdicts=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollout_verdicts.jsonl
