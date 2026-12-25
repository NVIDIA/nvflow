#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
test -s "/workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-4-evaluate/selected_answers/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl"
