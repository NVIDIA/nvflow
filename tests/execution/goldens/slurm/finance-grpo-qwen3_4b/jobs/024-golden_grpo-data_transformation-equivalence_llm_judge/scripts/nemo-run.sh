#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
python3 -m nvfinance.utils.shared.dataset_transformer /workspace/outputs/finance/demo/workflow-3-template-based-sdg/step-5-filter-answers/final_result.jsonl --output_file /workspace/outputs/finance/demo/workflow-5-grpo/step-1-data-transformation/equivalence_llm_judge/final_result.jsonl --source_format separated --reasoning_mode none --num_chunks 10 --deduplicate_by_uuid
