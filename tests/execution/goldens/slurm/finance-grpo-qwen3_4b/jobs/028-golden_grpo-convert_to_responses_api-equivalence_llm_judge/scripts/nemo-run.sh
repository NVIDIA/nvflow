#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python3 -m nvfinance.utils.rl.responses_api_converter /workspace/outputs/finance/demo/workflow-5-grpo/step-2-apply-prompt-template/equivalence_llm_judge /workspace/outputs/finance/demo/workflow-5-grpo/step-3-convert-to-responses-api/equivalence_llm_judge/final_result.jsonl
