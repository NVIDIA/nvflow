#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python -m nvflow.stages.sdg.document_grounded.preprocess construct_question_verify_input --input_dir /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-1-questions/generated --output_file /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-1-questions/verify_input.jsonl
