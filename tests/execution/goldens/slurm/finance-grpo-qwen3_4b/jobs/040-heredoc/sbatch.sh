#!/bin/bash
#SBATCH --job-name=golden_grpo-training-equivalence_llm_judge+finance_sec_search-judge-cleanup-0
#SBATCH --account=acct
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=0
#SBATCH --time=00:05:00
#SBATCH --output=/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge+finance_sec_search/grpo-qwen3-4b-16g-tp2-cp1-seq32k/training-logs/judge-cleanup-%j.log
#SBATCH --error=/workspace/outputs/finance/demo/workflow-5-grpo/qwen3_4b/step-8-training/equivalence_llm_judge+finance_sec_search/grpo-qwen3-4b-16g-tp2-cp1-seq32k/training-logs/judge-cleanup-%j.log
#SBATCH --dependency=afterany:700039
#SBATCH --qos=normal
#SBATCH --comment=nvflow,workflow=finance:grpo/qwen3_4b,stage=training,experiment=grpo-training-equivalence_llm_judge+finance_sec_search
scancel 700040 2>/dev/null || true
