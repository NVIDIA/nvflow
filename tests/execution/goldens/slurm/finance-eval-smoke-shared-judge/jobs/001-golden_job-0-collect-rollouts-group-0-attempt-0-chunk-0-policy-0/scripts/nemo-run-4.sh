#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
rm -f "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt"
if [ -f /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json ] && PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 3f2dbcf62122199baed45157413e4524b7afc8eff0b382fb04e7c53b49636241 --accept-behavior-sha256 be79b3a1ed896b3db3069249c8e01e75ceb2f10cd6b7d0956289f693b6d17db3 --shard-manifest /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/smoke/step-1-eval-data/secque/eval.jsonl --manifest-behavior-sha256 3f2dbcf62122199baed45157413e4524b7afc8eff0b382fb04e7c53b49636241 --accept-manifest-behavior-sha256 be79b3a1ed896b3db3069249c8e01e75ceb2f10cd6b7d0956289f693b6d17db3 && [ -f /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json ] && PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --completion /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json --behavior-sha256 3f2dbcf62122199baed45157413e4524b7afc8eff0b382fb04e7c53b49636241 --accept-behavior-sha256 be79b3a1ed896b3db3069249c8e01e75ceb2f10cd6b7d0956289f693b6d17db3 --shard-manifest /workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --source /workspace/outputs/finance/smoke/step-1-eval-data/secque/eval.jsonl --manifest-behavior-sha256 3f2dbcf62122199baed45157413e4524b7afc8eff0b382fb04e7c53b49636241 --accept-manifest-behavior-sha256 be79b3a1ed896b3db3069249c8e01e75ceb2f10cd6b7d0956289f693b6d17db3; then
  exit 0
fi
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

VLLM_PORT=$(find_free_port)
if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then
    mkdir -p "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs" || exit 1
    rm -f "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt" "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt"
    echo "$VLLM_PORT" > "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt" || exit 1
    VLLM_HOST=$({ getent ahostsv4 "$(hostname)" || true; hostname -I 2>/dev/null | tr ' ' '\n' || true; } | awk '$1 ~ /^(127|169\.254)\./ {next} $1 ~ /^[0-9.]+$/ && address == "" {address = $1} END {print address}')
    [ -n "$VLLM_HOST" ] || VLLM_HOST=$(hostname)
    printf '%s\n' "$VLLM_HOST" > "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0.txt" || exit 1
else
    echo "[dynamic-port] judge vLLM using port $VLLM_PORT (node ${SLURM_NODEID:-0})"
    if [ "${SLURM_NODEID:-0}" = "0" ]; then
        echo "$VLLM_PORT" > "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"
    fi
fi
ORIG_CMD=$(cat <<'__NVFLOW_VLLM_CMD__'
nvidia-smi && cd /nemo_run/code && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && python3 -m nvflow.integrations.model_servers.serve --server-type vllm     --model /hf_models/openai/gpt-oss-120b     --num_gpus 4     --num_nodes 1     --port __NVFLOW_DYNAMIC_PORT__     --max-model-len 32768 --async-scheduling --reasoning-parser openai_gptoss --override-generation-config '{"temperature":0.0}'
__NVFLOW_VLLM_CMD__
)
eval "$(echo "$ORIG_CMD" | sed "s/__NVFLOW_DYNAMIC_PORT__/$VLLM_PORT/g")"

NVFLOW_SERVER_STATUS=$?
touch "/workspace/outputs/finance/smoke/qwen3-4b/collect-rollouts/secque/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_judge_job-0-collect-rollouts-group-0-attempt-0-judge-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" 2>/dev/null || true
[ "${NVFLOW_ENGINE:-}" != "ray" ] || exit "$NVFLOW_SERVER_STATUS"
echo "[nvflow] Judge 0 exited with status $NVFLOW_SERVER_STATUS; the job carries on" >&2
while :; do sleep 3600; done
