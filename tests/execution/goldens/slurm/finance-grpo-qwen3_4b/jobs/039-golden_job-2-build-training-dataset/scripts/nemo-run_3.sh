#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -e
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.validate_dataset_selection --profiled /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/profiled.jsonl --train /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/train.jsonl --report /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/selection_report.json --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/completion.json --diagnostics /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/diagnostics/unprofiled_samples.jsonl --selection-sha256 b161c0c7cda11e0960a7670776345126e14b3176d0ee48be00adf8ba422a188a; then
    exit 0
  fi
  rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/completion.json
fi
echo "Build Profiled and Training Datasets"
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.build_training_dataset \
    --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/finance_sec_search/train.jsonl \
    --profile /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-1-analyze-rollouts/outputs/rollouts_reward_profiling.jsonl \
    --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl \
    --rollouts /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl \
    --rollout-completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-1-analyze-rollouts/completion.json \
    --profiled-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/profiled.jsonl \
    --training-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/train.jsonl \
    --report-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/selection_report.json \
    --completion-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/completion.json \
    --diagnostics-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/jobs/job-2-build-training-dataset/diagnostics/unprofiled_samples.jsonl \
    --responses-create-params-overrides '{"max_output_tokens":32768}' \
    --spec '{"agent":null,"join_key":"uuid","min_std":1e-06,"mode":"scalar_variance","provenance":{"agent_name":"finance_agent","judge_model":"/hf_models/openai/gpt-oss-120b","policy_model":"/hf_models/Qwen/Qwen3-4B"},"success_comparator":"ge","success_threshold":1.0,"unprofiled_samples":"separate"}'
printf '%s\n' 'Done. Training data in /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/finance_sec_search/train.jsonl'
