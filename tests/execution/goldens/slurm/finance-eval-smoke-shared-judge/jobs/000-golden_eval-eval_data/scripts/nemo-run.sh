#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -e
export PATH=/opt/nemo_gym_venv/bin:$PATH
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE && cd /opt/nemo-gym && if [ -s /workspace/outputs/finance/smoke/step-1-eval-data/secque/eval.jsonl ]; then echo 'Using prepared data: /workspace/outputs/finance/smoke/step-1-eval-data/secque/eval.jsonl'; else gym eval prepare --benchmark secque +use_cached_prepared_benchmarks=true && mkdir -p /workspace/outputs/finance/smoke/step-1-eval-data/secque && gym dataset render +input_jsonl_fpath=benchmarks/secque/data/secque_benchmark.jsonl +prompt_config='/nemo_run/code/projects/finance/workflows/eval/prompts/secque.yaml' +output_jsonl_fpath=/workspace/outputs/finance/smoke/step-1-eval-data/secque/eval.jsonl; fi
