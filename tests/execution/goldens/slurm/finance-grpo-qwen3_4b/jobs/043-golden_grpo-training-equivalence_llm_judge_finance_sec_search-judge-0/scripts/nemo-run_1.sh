#!/usr/bin/bash
export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge+finance_sec_search/grpo-qwen3-4b-16g-tp2-cp1-seq32k/judge_host.txt && JUDGE_PORT=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('', 0))
    print(sock.getsockname()[1])
PY
); SERVER_HOST=; if [ "${NVFLOW_ENGINE:-}" = "ray" ]; then SERVER_HOST=$({ getent ahostsv4 "$(hostname)" || true; hostname -I 2>/dev/null | tr ' ' '\n' || true; } | awk '$1 ~ /^(127|169\.254)\./ {next} $1 ~ /^[0-9.]+$/ && address == "" {address = $1} END {print address}'); fi; [ -n "$SERVER_HOST" ] || SERVER_HOST=$(hostname); printf "%s:%s\n" "$SERVER_HOST" "$JUDGE_PORT" > /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge+finance_sec_search/grpo-qwen3-4b-16g-tp2-cp1-seq32k/judge_host.txt && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}" && nvidia-smi && cd "$NVFLOW_CODE_ROOT" && export PYTHONPATH=$PYTHONPATH:$NVFLOW_CODE_ROOT && python3 -m nvflow.integrations.model_servers.serve --server-type vllm    --model /hf_models/openai/gpt-oss-120b    --num_gpus 4    --num_nodes 1    --port "$JUDGE_PORT"    --max-model-len 32768 --async-scheduling --reasoning-parser openai_gptoss --override-generation-config '{"temperature":0.0}'
