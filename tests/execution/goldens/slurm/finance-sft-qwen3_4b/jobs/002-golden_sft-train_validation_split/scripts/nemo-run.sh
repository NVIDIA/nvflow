#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python -m nvflow.stages.data.dataset_splitter     '/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-1-prepare-for-sft/final_result.jsonl'     --output_dir '/workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-2-train-validation-split'     --val_ratio 0.1     --stratify_by 'question_type'     --random_seed 42 --fields 'messages' 'metadata'
