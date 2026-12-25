#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
rm -f "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt"
if [ -f /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json ] && PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/completion.json --behavior-sha256 ec5800b91ec315c187a9a054372177d9535de72f58077faaafb1ca9efc4640c7 --accept-behavior-sha256 b793ed1cf60d708527092621bd9b4f1ebf7a263e6b4ad002e78c5c0be913072c --shard-manifest /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/chunks/chunk-0/manifest.json --source /workspace/outputs/finance/demo/workflow-1-baseline-eval/step-1-eval-data/financebench/eval.jsonl --manifest-behavior-sha256 ec5800b91ec315c187a9a054372177d9535de72f58077faaafb1ca9efc4640c7 --accept-manifest-behavior-sha256 b793ed1cf60d708527092621bd9b4f1ebf7a263e6b4ad002e78c5c0be913072c; then
  exit 0
fi
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

VLLM_PORT=$(find_free_port)
if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then
    mkdir -p "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs" || exit 1
    rm -f "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt" "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt"
    echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt" || exit 1
    VLLM_HOST=$({ getent ahostsv4 "$(hostname)" || true; hostname -I 2>/dev/null | tr ' ' '\n' || true; } | awk '$1 ~ /^(127|169\.254)\./ {next} $1 ~ /^[0-9.]+$/ && address == "" {address = $1} END {print address}')
    [ -n "$VLLM_HOST" ] || VLLM_HOST=$(hostname)
    printf '%s\n' "$VLLM_HOST" > "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0.txt" || exit 1
else
    echo "[dynamic-port] policy vLLM using port $VLLM_PORT (node ${SLURM_NODEID:-0})"
    if [ "${SLURM_NODEID:-0}" = "0" ]; then
        echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"
    fi
fi
ORIG_CMD=$(cat <<'__NVFLOW_VLLM_CMD__'
nvidia-smi && cd /nemo_run/code && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && python3 -m nvflow.integrations.model_servers.serve --server-type vllm     --model /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-4-training/model-qwen3-4b-8g-tp2-pp1-cp2-seq32k/hf_models/step_10     --num_gpus 4     --num_nodes 1     --port __NVFLOW_DYNAMIC_PORT__     --max-model-len 40960 --dtype bfloat16 --reasoning-parser qwen3
__NVFLOW_VLLM_CMD__
)
eval "$(echo "$ORIG_CMD" | sed "s/__NVFLOW_DYNAMIC_PORT__/$VLLM_PORT/g")"

NVFLOW_SERVER_STATUS=$?
touch "/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-5-eval/step-10/collect-rollouts/financebench/jobs/job-0-collect-rollouts/groups/group-0/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-0-attempt-0-chunk-0_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" 2>/dev/null || true
[ "${NVFLOW_ENGINE:-}" != "ray" ] || exit "$NVFLOW_SERVER_STATUS"
echo "[nvflow] Chunk 0's policy exited with status $NVFLOW_SERVER_STATUS; the job carries on" >&2
while :; do sleep 3600; done
