#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json ] && PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.native_sharding validate --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts_materialized_inputs.jsonl --successes /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/outputs/rollouts.jsonl --completion /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/completion.json --behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9 --shard-manifest /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/manifest.json --source /workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/.responses_api_input.jsonl --manifest-behavior-sha256 81cf2ccd7ebfeca343387e10c9be1d80604c7e3efd26dd71222f0aa80b7d5475 --accept-manifest-behavior-sha256 476f95f421e9ce94e7564ffd23f5b3158454e91a2ea36f3228e66bb014443db9; then
  exit 0
fi
find_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()"
}

VLLM_PORT=$(find_free_port)
if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then
    mkdir -p "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs" || exit 1
    rm -f "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt" "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt"
    echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt" || exit 1
    VLLM_HOST=$({ getent ahostsv4 "$(hostname)" || true; hostname -I 2>/dev/null | tr ' ' '\n' || true; } | awk '$1 ~ /^(127|169\.254)\./ {next} $1 ~ /^[0-9.]+$/ && address == "" {address = $1} END {print address}')
    [ -n "$VLLM_HOST" ] || VLLM_HOST=$(hostname)
    printf '%s\n' "$VLLM_HOST" > "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_host_policy_job-0-collect-rollouts-chunk-5-attempt-0.txt" || exit 1
else
    echo "[dynamic-port] policy vLLM using port $VLLM_PORT (node ${SLURM_NODEID:-0})"
    if [ "${SLURM_NODEID:-0}" = "0" ]; then
        echo "$VLLM_PORT" > "/workspace/outputs/finance/demo/workflow-5-grpo/step-0-validate-questions/equivalence_llm_judge/phase2_llm/gym/jobs/job-0-collect-rollouts/chunks/chunk-5/attempts/attempt-0/logs/.vllm_port_policy_job-0-collect-rollouts-chunk-5-attempt-0_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}.txt"
    fi
fi
ORIG_CMD=$(cat <<'__NVFLOW_VLLM_CMD__'
nvidia-smi && cd /nemo_run/code && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && python3 -m nvflow.integrations.model_servers.serve --server-type vllm     --model /hf_models/openai/gpt-oss-120b     --num_gpus 1     --num_nodes 1     --port __NVFLOW_DYNAMIC_PORT__     --max-model-len 65536 --async-scheduling
__NVFLOW_VLLM_CMD__
)
eval "$(echo "$ORIG_CMD" | sed "s/__NVFLOW_DYNAMIC_PORT__/$VLLM_PORT/g")"
