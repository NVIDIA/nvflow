#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python /nemo_run/code/projects/finance/nvfinance/utils/sdg/sec_question_prep.py --input_folder /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-0-preprocess/jsonl --output_file /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-1-questions/generate_input.jsonl
