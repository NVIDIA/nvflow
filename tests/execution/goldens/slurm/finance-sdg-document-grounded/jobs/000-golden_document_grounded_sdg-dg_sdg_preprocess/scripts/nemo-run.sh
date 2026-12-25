#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python3 -m nvfinance.utils.sdg.dg_sdg_data_preprocess --input_dir /workspace/outputs/finance/demo/workflow-2-download-sec/step-0-download/data --output_dir /workspace/outputs/finance/demo/workflow-3-document-grounded-sdg/step-0-preprocess --distribution_dir /nemo_run/code/projects/finance/workflows/sdg/dg_sdg_distribution --max_tokens 3000 --overlap_tokens 500 --total_samples 150000 --max_skip_count 20000 --seed 42
