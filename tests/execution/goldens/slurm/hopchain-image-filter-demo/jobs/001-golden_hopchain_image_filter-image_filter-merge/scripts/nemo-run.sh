#!/usr/bin/bash
export HYDRA_FULL_ERROR=1 && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -euo pipefail
if [ -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl ] && [ -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl.done ]; then
  echo 'merged generation output already complete; skipping'
  exit 0
fi
rm -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl.done
[ -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output_chunk_0.jsonl ] && [ -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output_chunk_0.jsonl.done ] || { echo 'incomplete generation chunk: /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output_chunk_0.jsonl' >&2; exit 1; }
python -m nemo_skills.inference.merge_chunks /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output_chunk_0.jsonl
(
PYTHONPATH="/nemo_run/code:$PYTHONPATH" python3 -m nvhopchain.utils.image_filter_postprocess --input "/workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl" --output "/workspace/outputs/hopchain/image_filter/execution/demo/image-filter/final_output.jsonl" --min-complexity-score 4 --allowed-quality-rating "High" --allowed-quality-rating "Medium"
)
test -f /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl
touch /workspace/outputs/hopchain/image_filter/execution/demo/image-filter/output.jsonl.done
