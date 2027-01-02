#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python -m nvfinance.utils.sft.sequence_batcher '/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-2-train-validation-split/rendered/train.jsonl' --output_dir '/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-3-sequence-length-grouping' --to_bucket --bucket_sizes 16000 24000 32000 48000 --tokenizer_path '/hf_models/Qwen/Qwen3-4B'
