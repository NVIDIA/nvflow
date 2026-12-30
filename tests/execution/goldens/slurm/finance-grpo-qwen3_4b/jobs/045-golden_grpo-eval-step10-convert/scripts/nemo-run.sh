#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -e
true
bash -c '
set -euo pipefail

CKPT_ROOT="/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge/grpo-qwen3-4b-16g-tp2-cp1-seq32k"
STEP_NAME="step_10"
HF_OUTPUT="/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge/grpo-qwen3-4b-16g-tp2-cp1-seq32k/hf_models/step_10"

# Skip if already converted
if [ -f "$HF_OUTPUT/config.json" ]; then
    echo "HF model already exists at $HF_OUTPUT — skipping"
    exit 0
fi

# Resolve run_path: flat layout or nested GRPO subdirectory
if [ -d "$CKPT_ROOT/checkpoints/$STEP_NAME/policy/weights" ]; then
    RUN_PATH="$CKPT_ROOT"
else
    RUN_PATH=""
    for d in "$CKPT_ROOT"/*/; do
        if [ -d "${d}checkpoints/$STEP_NAME/policy/weights" ]; then
            RUN_PATH="${d%/}"
            break
        fi
    done
    if [ -z "$RUN_PATH" ]; then
        echo "ERROR: No checkpoint for $STEP_NAME under $CKPT_ROOT" >&2
        exit 1
    fi
fi

STEP_DIR="$RUN_PATH/checkpoints/$STEP_NAME"
WEIGHTS_DIR="$STEP_DIR/policy/weights"
MODEL_DIR="$WEIGHTS_DIR/model"
echo "Resolved run path: $RUN_PATH"

# Auto-detect format: safetensors shards (shard-*.safetensors) or DCP (.metadata)
if ls "$MODEL_DIR"/shard-*.safetensors 1>/dev/null 2>&1; then
    echo "Detected safetensors checkpoint"
    echo "Consolidating: $MODEL_DIR -> $HF_OUTPUT"

    if [ -x /opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python ]; then   CONVERT_PYTHON=/opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python; else   echo "ERROR: qualified nemo-rl image is missing /opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python (automodel)" >&2;   exit 1; fi
    # The shards can hold float32 weights; export them in the training precision.
    PRECISION=$($CONVERT_PYTHON - "$STEP_DIR/config.yaml" <<"PY"
import sys
import yaml
print(yaml.safe_load(open(sys.argv[1]))["policy"]["precision"])
PY
    )
    $CONVERT_PYTHON /opt/nemo-rl/3rdparty/Automodel-workspace/Automodel/tools/offline_hf_consolidation.py \
        --model-name unused \
        --input-dir "$MODEL_DIR" \
        --output-dir "$HF_OUTPUT" \
        --cast-dtype "$PRECISION"

    rsync -ahP "$STEP_DIR/policy/tokenizer/" "$HF_OUTPUT/"
    echo "Safetensors consolidation complete: $HF_OUTPUT"
else
    echo "Detected DCP checkpoint"
    echo "Converting: $STEP_DIR -> $HF_OUTPUT"

    if [ -x /opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python ]; then   CONVERT_PYTHON=/opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python; else   echo "ERROR: qualified nemo-rl image is missing /opt/ray_venvs/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python (automodel)" >&2;   exit 1; fi
    cd /opt/nemo-rl
    $CONVERT_PYTHON examples/converters/convert_dcp_to_hf.py \
        --config="$STEP_DIR/config.yaml" \
        --dcp-ckpt-path="$WEIGHTS_DIR" \
        --hf-ckpt-path="$HF_OUTPUT"

    rsync -ahP "$STEP_DIR/policy/tokenizer/" "$HF_OUTPUT/"
    echo "DCP conversion complete: $HF_OUTPUT"
fi
'
