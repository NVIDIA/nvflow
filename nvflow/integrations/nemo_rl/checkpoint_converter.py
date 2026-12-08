# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Megatron and DCP (FSDP) → HuggingFace checkpoint conversion scripts.

Each builder returns the bash a conversion job runs in the nemo-rl container,
around the converters NeMo-RL ships there: convert_megatron_to_hf.py for
Megatron, and convert_dcp_to_hf.py or Automodel's offline consolidation for FSDP.

Usage (from eval stage):
    from nvflow.integrations.nemo_rl.checkpoint_converter import (
        build_conversion_script,       # Megatron
        build_dcp_conversion_script,   # DCP/FSDP
        get_hf_output_paths,
    )
"""

from pathlib import Path

_BASE_MODEL_FILES = [
    # Tokenizer files (Bridge re-serializes via transformers, corrupting them)
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    # Model config files (Bridge rewrites with newer transformers format,
    # which can change field names/structure that vLLM depends on)
    "config.json",
    "generation_config.json",
]


def get_hf_output_paths(run_path: str | Path, step: int | str) -> tuple[Path, Path]:
    """
    Derive HF model and log paths for a given training run and step.

    Given a training run at:
        .../model-qwen3-14b-256g-tp4-pp1-cp8-seq48k

    Returns paths for step 5000:
        HF model: .../hf_models/step_5000
        Logs: .../hf_models/convert-logs/step_5000

    Args:
        run_path: Path to training run directory
        step: Checkpoint step number

    Returns:
        Tuple of (hf_model_path, convert_log_dir)
    """
    run_path = Path(run_path)
    step_name = f"step_{step}"

    hf_model_path = run_path / "hf_models" / step_name
    convert_log_dir = run_path / "hf_models" / "convert-logs" / step_name

    return hf_model_path, convert_log_dir


MEGATRON_VENV_PYTHON = (
    "/opt/ray_venvs/"
    "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
    "/bin/python"
)

# The Automodel worker environment has both the safetensors tooling and the
# torch DCP support the FSDP checkpoint converters need.
AUTOMODEL_VENV_PYTHON = (
    "/opt/ray_venvs/"
    "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
    "/bin/python"
)


def build_conversion_script(
    megatron_path: str | Path,
    hf_output_path: str | Path,
    model_name: str,
    *,
    strict: bool = True,
) -> str:
    """
    Build a bash script that converts one Megatron checkpoint step.

    The script runs NeMo-RL's convert_megatron_to_hf.py on the step's saved run
    config, with the Megatron Ray venv Python because the megatron package
    (including megatron.bridge) is only installed there, not in
    /opt/nemo_rl_venv/. It then copies the base model's config and tokenizer
    files into the export.

    Args:
        megatron_path: Path to the checkpoint step (e.g., .../checkpoints/step_5000)
        hf_output_path: Where to save HF model
        model_name: HF model the checkpoint was trained from
        strict: False passes --no-strict, which saves the export even when the
            checkpoint lacks tensors the base model has, such as an MTP layer
            that training turned off

    Returns:
        Bash script as a string
    """
    from nvflow.execution.runtime import ray_venv_python_preamble

    megatron_preamble = ray_venv_python_preamble(MEGATRON_VENV_PYTHON, "mcore")
    base_model_files = " ".join(_BASE_MODEL_FILES)
    no_strict = "" if strict else " \\\n    --no-strict"
    script = f"""
set -euo pipefail

STEP_DIR="{megatron_path}"
HF_OUTPUT="{hf_output_path}"
BASE_MODEL="{model_name}"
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

{megatron_preamble}
cd /opt/nemo-rl
$CONVERT_PYTHON examples/converters/convert_megatron_to_hf.py \\
    --config "$STEP_DIR/config.yaml" \\
    --hf-model-name "$BASE_MODEL" \\
    --megatron-ckpt-path "$WEIGHTS_DIR" \\
    --hf-ckpt-path "$HF_OUTPUT"{no_strict}

for name in {base_model_files}; do
    if [ -f "$BASE_MODEL/$name" ]; then
        cp "$BASE_MODEL/$name" "$HF_OUTPUT/$name"
    fi
done
echo "Megatron conversion complete: $HF_OUTPUT"
"""
    return script


def build_dcp_conversion_script(
    checkpoint_path: str | Path,
    step: int,
    hf_output_path: str | Path,
) -> str:
    """Build a bash script that converts an FSDP (Automodel) checkpoint to HF format.

    Supports both checkpoint formats:
    - **DCP**: ``.metadata`` → ``convert_dcp_to_hf.py`` in the Automodel Ray venv.
    - **Safetensors**: ``shard-*.safetensors`` → ``offline_hf_consolidation.py``
      in the Automodel Ray venv.

    The script runs ON THE CLUSTER. It resolves the run subdirectory under
    checkpoint_path (flat or GRPO layout), auto-detects the format, then
    calls the appropriate converter.

    Args:
        checkpoint_path: Parent dir (e.g. .../step-8-training/equivalence_llm_judge)
            — may contain a nested run dir like grpo-qwen3-4b-.../checkpoints/step_N/...
        step: Checkpoint step number
        hf_output_path: Where to write HF model (known at submit time)
    """
    from nvflow.execution.runtime import ray_venv_python_preamble

    step_name = f"step_{step}"
    script = f"""
set -euo pipefail

CKPT_ROOT="{checkpoint_path}"
STEP_NAME="{step_name}"
HF_OUTPUT="{hf_output_path}"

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
        if [ -d "${{d}}checkpoints/$STEP_NAME/policy/weights" ]; then
            RUN_PATH="${{d%/}}"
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

    {ray_venv_python_preamble(AUTOMODEL_VENV_PYTHON, "automodel")}
    # The shards can hold float32 weights; export them in the training precision.
    PRECISION=$($CONVERT_PYTHON - "$STEP_DIR/config.yaml" <<"PY"
import sys
import yaml
print(yaml.safe_load(open(sys.argv[1]))["policy"]["precision"])
PY
    )
    $CONVERT_PYTHON /opt/nemo-rl/3rdparty/Automodel-workspace/Automodel/tools/offline_hf_consolidation.py \\
        --model-name unused \\
        --input-dir "$MODEL_DIR" \\
        --output-dir "$HF_OUTPUT" \\
        --cast-dtype "$PRECISION"

    rsync -ahP "$STEP_DIR/policy/tokenizer/" "$HF_OUTPUT/"
    echo "Safetensors consolidation complete: $HF_OUTPUT"
else
    echo "Detected DCP checkpoint"
    echo "Converting: $STEP_DIR -> $HF_OUTPUT"

    {ray_venv_python_preamble(AUTOMODEL_VENV_PYTHON, "automodel")}
    cd /opt/nemo-rl
    $CONVERT_PYTHON examples/converters/convert_dcp_to_hf.py \\
        --config="$STEP_DIR/config.yaml" \\
        --dcp-ckpt-path="$WEIGHTS_DIR" \\
        --hf-ckpt-path="$HF_OUTPUT"

    rsync -ahP "$STEP_DIR/policy/tokenizer/" "$HF_OUTPUT/"
    echo "DCP conversion complete: $HF_OUTPUT"
fi
"""
    return script
