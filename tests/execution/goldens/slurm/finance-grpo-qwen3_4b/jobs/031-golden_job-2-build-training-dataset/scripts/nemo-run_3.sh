#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && export NVFLOW_CODE_ROOT="${NVFLOW_CODE_ROOT:-/nemo_run/code}"
set -e
if [ -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/completion.json ]; then
  if PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.validate_dataset_selection --profiled /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/profiled.jsonl --train /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/train.jsonl --report /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/selection_report.json --completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/completion.json --diagnostics /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/diagnostics/unprofiled_samples.jsonl --selection-sha256 03125d117ec13124c9ce557fc9a12e2b14934e356fe5309862197114b8435019; then
    exit 0
  fi
  rm -f /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/completion.json
fi
echo "Build Profiled and Training Datasets"
PYTHONPATH="/nemo_run/code${PYTHONPATH:+:$PYTHONPATH}" python3 -m nvflow.integrations.nemo_gym.workers.build_training_dataset \
    --source /workspace/outputs/finance/demo/workflow-5-grpo/step-4-prepare-data/equivalence_llm_judge/train.jsonl \
    --profile /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-1-analyze-rollouts/outputs/rollouts_reward_profiling.jsonl \
    --materialized-inputs /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-1-analyze-rollouts/outputs/rollouts_materialized_inputs.jsonl \
    --rollouts /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-1-analyze-rollouts/outputs/rollouts.jsonl \
    --rollout-completion /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-1-analyze-rollouts/completion.json \
    --profiled-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/profiled.jsonl \
    --training-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/train.jsonl \
    --report-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/selection_report.json \
    --completion-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/completion.json \
    --diagnostics-output /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/jobs/job-2-build-training-dataset/diagnostics/unprofiled_samples.jsonl \
    --spec '{"agent":null,"join_key":"uuid","min_std":1e-06,"mode":"scalar_variance","provenance":{"agent_name":"equivalence_llm_judge_simple_agent","judge_model":"/hf_models/openai/gpt-oss-120b","policy_model":"/hf_models/Qwen/Qwen3-4B"},"success_comparator":"ge","success_threshold":1.0,"unprofiled_samples":"separate"}'
printf '%s\n' 'Done. Training data in /workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-5-collect-rollouts/equivalence_llm_judge/train.jsonl'
