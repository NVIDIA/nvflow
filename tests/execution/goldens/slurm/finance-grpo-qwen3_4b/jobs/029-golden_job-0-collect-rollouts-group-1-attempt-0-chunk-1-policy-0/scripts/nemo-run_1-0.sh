#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
rm -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt"
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json ] && PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/completion.json --behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/chunks/chunk-1/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl --manifest-behavior-sha256 265ca543f5f006e14fc265d75deb9148c768dd96265e4c9f32a4e57d28771242 --accept-manifest-behavior-sha256 3fae395ed63ad5b6c5d49be7b30881d0ba803887aefce772e8c85fe17f195e3b; then
  exit 0
fi
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

VLLM_PORT=$(find_free_port)
if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then
    mkdir -p "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs" || exit 1
    rm -f "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt" "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt"
    echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt" || exit 1
    VLLM_HOST=$({ getent ahostsv4 "$(hostname)" || true; hostname -I 2>/dev/null | tr ' ' '\n' || true; } | awk '$1 ~ /^(127|169\.254)\./ {next} $1 ~ /^[0-9.]+$/ && address == "" {address = $1} END {print address}')
    [ -n "$VLLM_HOST" ] || VLLM_HOST=$(hostname)
    printf '%s\n' "$VLLM_HOST" > "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1.txt" || exit 1
else
    echo "[dynamic-port] policy vLLM using port $VLLM_PORT (node ${SLURM_NODEID:-0})"
    if [ "${SLURM_NODEID:-0}" = "0" ]; then
        echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"
    fi
fi
ORIG_CMD=$(cat <<'__NVFLOW_VLLM_CMD__'
nvidia-smi && cd /nemo_run/code && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && python3 -m nvflow.integrations.model_servers.serve --server-type vllm     --model /hf_models/Qwen/Qwen3-4B     --num_gpus 4     --num_nodes 1     --port __NVFLOW_DYNAMIC_PORT__     --max-model-len 32768 --dtype bfloat16 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --compilation-config '{"pass_config":{"fuse_allreduce_rms":false}}'
__NVFLOW_VLLM_CMD__
)
eval "$(echo "$ORIG_CMD" | sed "s/__NVFLOW_DYNAMIC_PORT__/$VLLM_PORT/g")"

NVFLOW_SERVER_STATUS=$?
touch "/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-0-collect-rollouts/groups/group-1/attempts/attempt-0/logs/.vllm_exit_policy_job-0-collect-rollouts-group-1-attempt-0-chunk-1_${SLURM_JOB_ID:-}_${SLURM_RESTART_COUNT:-0}.txt" 2>/dev/null || true
[ "${NVFLOW_ENGINE:-}" != "ray" ] || exit "$NVFLOW_SERVER_STATUS"
echo "[nvflow] Chunk 1's policy exited with status $NVFLOW_SERVER_STATUS; the job carries on" >&2
while :; do sleep 3600; done
