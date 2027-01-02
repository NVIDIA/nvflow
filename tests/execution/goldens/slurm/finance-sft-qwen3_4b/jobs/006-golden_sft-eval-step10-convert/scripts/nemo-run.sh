#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -e
true
bash -c '
set -euo pipefail

STEP_DIR="/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-4-training/model-qwen3-4b-8g-tp2-pp1-cp2-seq32k/checkpoints/step_10"
HF_OUTPUT="/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-4-training/model-qwen3-4b-8g-tp2-pp1-cp2-seq32k/hf_models/step_10"
BASE_MODEL="/hf_models/Qwen/Qwen3-4B"
WEIGHTS_DIR="$STEP_DIR/policy/weights/iter_0000000"

# Skip if already converted
if [ -f "$HF_OUTPUT/config.json" ]; then
    echo "HF model already exists at $HF_OUTPUT — skipping"
    exit 0
fi
if [ ! -d "$WEIGHTS_DIR" ]; then
    echo "ERROR: No Megatron checkpoint at $WEIGHTS_DIR" >&2
    exit 1
fi
if [ ! -f "$STEP_DIR/config.yaml" ]; then
    echo "ERROR: No run config at $STEP_DIR/config.yaml" >&2
    exit 1
fi

if [ -x /opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python ]; then   CONVERT_PYTHON=/opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python; else   echo "ERROR: qualified nemo-rl image is missing /opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python (mcore)" >&2;   exit 1; fi
cd /opt/nemo-rl
$CONVERT_PYTHON examples/converters/convert_megatron_to_hf.py \
    --config "$STEP_DIR/config.yaml" \
    --hf-model-name "$BASE_MODEL" \
    --megatron-ckpt-path "$WEIGHTS_DIR" \
    --hf-ckpt-path "$HF_OUTPUT"

for name in tokenizer_config.json tokenizer.json chat_template.jinja special_tokens_map.json vocab.json merges.txt tokenizer.model added_tokens.json config.json generation_config.json; do
    if [ -f "$BASE_MODEL/$name" ]; then
        cp "$BASE_MODEL/$name" "$HF_OUTPUT/$name"
    fi
done
echo "Megatron conversion complete: $HF_OUTPUT"
'
