#!/bin/bash
# ============================================================================
# Convert Training Checkpoint to HuggingFace Format
# ============================================================================
# Converts a Megatron or FSDP checkpoint to HuggingFace format.
#
# Supported backends:
#   megatron (default): Megatron DCP checkpoints (.distcp shards), through
#                       NeMo-RL's convert_megatron_to_hf.py; the export gets
#                       the base model's config and tokenizer files.
#   fsdp:               FSDP (Automodel) checkpoints; auto-detects safetensors
#                       or DCP through the shared conversion builder.
#
# Usage:
#   ./projects/finance/scripts/convert_checkpoint_to_hf.sh [OPTIONS]
#
# Required:
#   --model-name NAME        HF model name or path (e.g., Qwen/Qwen3-30B-A3B)
#   --checkpoint-dir PATH    Path to checkpoints dir (contains step_N/)
#   --step NUMBER            Step number to convert
#
# Optional:
#   --backend BACKEND        megatron (default) or fsdp
#   --output-dir PATH        Output path (default: ../manual_conversion/hf/step_N)
#   --cluster NAME           Cluster config name (default: my_cluster)
#   --num-gpus N             GPUs for conversion job (default: 4)
#   --no-strict              megatron: save the export even when the checkpoint
#                            lacks tensors the base model has, such as an MTP
#                            layer that training turned off
#
# Examples:
#   # Convert Megatron checkpoint (GSPO Qwen3-30B-A3B)
#   ./projects/finance/scripts/convert_checkpoint_to_hf.sh \
#       --model-name /hf_models/Qwen/Qwen3-30B-A3B \
#       --checkpoint-dir /workspace/outputs/.../checkpoints \
#       --step 18
#
#   # Convert FSDP checkpoint
#   ./projects/finance/scripts/convert_checkpoint_to_hf.sh \
#       --model-name Qwen/Qwen3-14B \
#       --checkpoint-dir /workspace/outputs/.../checkpoints \
#       --step 500 \
#       --backend fsdp
# ============================================================================

set -euo pipefail

# ============================================================================
# Parse Arguments
# ============================================================================
MODEL_NAME=""
CHECKPOINT_DIR=""
STEP_NUMBER=""
OUTPUT_DIR=""
BACKEND="megatron"
CLUSTER="my_cluster"
NUM_GPUS=4
STRICT=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --model-name)      MODEL_NAME="$2"; shift 2 ;;
        --checkpoint-dir)  CHECKPOINT_DIR="$2"; shift 2 ;;
        --step)            STEP_NUMBER="$2"; shift 2 ;;
        --output-dir)      OUTPUT_DIR="$2"; shift 2 ;;
        --backend)         BACKEND="$2"; shift 2 ;;
        --cluster)         CLUSTER="$2"; shift 2 ;;
        --num-gpus)        NUM_GPUS="$2"; shift 2 ;;
        --no-strict)       STRICT=0; shift ;;
        -h|--help)         head -44 "$0" | tail -43; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# Validate required args
for arg_name in MODEL_NAME CHECKPOINT_DIR STEP_NUMBER; do
    if [[ -z "${!arg_name}" ]]; then
        echo "Error: --$(echo "$arg_name" | tr '_' '-' | tr '[:upper:]' '[:lower:]') is required" >&2
        echo "Run with --help for usage" >&2
        exit 1
    fi
done

if [[ "$BACKEND" != "megatron" && "$BACKEND" != "fsdp" ]]; then
    echo "Error: --backend must be 'megatron' or 'fsdp'" >&2
    exit 1
fi

# Derive paths
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUN_ROOT="$(dirname "$CHECKPOINT_DIR")"
STEP_PATH="${CHECKPOINT_DIR}/step_${STEP_NUMBER}"
OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "$CHECKPOINT_DIR")/manual_conversion/hf/step_${STEP_NUMBER}}"
LOG_DIR="$(dirname "$CHECKPOINT_DIR")/manual_conversion/logs/step_${STEP_NUMBER}"
EXPNAME="convert-$(basename "$(dirname "$CHECKPOINT_DIR")")-step${STEP_NUMBER}"

echo "============================================"
echo "Checkpoint to HuggingFace Conversion"
echo "============================================"
echo ""
echo "  Model:       ${MODEL_NAME}"
echo "  Backend:     ${BACKEND}"
echo "  Step:        ${STEP_NUMBER}"
echo "  Input:       ${STEP_PATH}"
echo "  Output:      ${OUTPUT_DIR}"
echo "  Cluster:     ${CLUSTER}"
echo "  GPUs:        ${NUM_GPUS}"
echo ""

# ============================================================================
# Build Conversion Command
# ============================================================================
cd "$REPO_ROOT"

if [[ "$BACKEND" == "megatron" ]]; then
    # Same builder as automated evaluation.
    FULL_CMD="$(
        PYTHONPATH="${REPO_ROOT}" \
            uv run --no-sync python - \
            "${STEP_PATH}" "${OUTPUT_DIR}" "${MODEL_NAME}" "${STRICT}" <<'PY'
import sys

from nvflow.integrations.nemo_rl.checkpoint_converter import build_conversion_script

print(
    build_conversion_script(
        megatron_path=sys.argv[1],
        hf_output_path=sys.argv[2],
        model_name=sys.argv[3],
        strict=sys.argv[4] == "1",
    ).strip()
)
PY
    )"
else
    # Same format-detecting builder as automated evaluation.
    FULL_CMD="$(
        PYTHONPATH="${REPO_ROOT}" \
            uv run --no-sync python - \
            "${RUN_ROOT}" "${STEP_NUMBER}" "${OUTPUT_DIR}" <<'PY'
import sys

from nvflow.integrations.nemo_rl.checkpoint_converter import (
    build_dcp_conversion_script,
)

print(
    build_dcp_conversion_script(
        checkpoint_path=sys.argv[1],
        step=int(sys.argv[2]),
        hf_output_path=sys.argv[3],
    ).strip()
)
PY
    )"
fi

# ============================================================================
# Submit Job
# ============================================================================
echo "Submitting conversion job..."
echo ""

uv run ns run_cmd \
    --cluster "${CLUSTER}" \
    --num_gpus "${NUM_GPUS}" \
    --container "nemo-rl" \
    --expname "${EXPNAME}" \
    --log_dir "${LOG_DIR}" \
    --command "${FULL_CMD}"

echo ""
echo "============================================"
echo "Job submitted!"
echo "============================================"
echo ""
echo "Monitor logs at: ${LOG_DIR}"
echo "Output HF model: ${OUTPUT_DIR}"
echo ""
