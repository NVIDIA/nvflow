#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python -m nvflow.stages.sdg.document_grounded.genselect merge --input_dir=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-2-answers/generated --output_file=/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-3-genselect/selected_answers_prepped.jsonl
