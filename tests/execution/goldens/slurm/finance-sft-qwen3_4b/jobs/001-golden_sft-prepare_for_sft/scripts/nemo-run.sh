#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python3 -m nvfinance.utils.sft.prepare_messages --input_dir /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-0-data-transformation/chunks --prompt_config '/nemo_run/code/projects/finance/prompts/secque_template.yaml' --output_file /workspace/outputs/finance/demo/workflow-4-sft/qwen3_4b/step-1-prepare-for-sft/final_result.jsonl
