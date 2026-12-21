#!/usr/bin/bash
export PYTHONPATH=$PYTHONPATH:/nemo_run/code && cd /nemo_run/code && nvidia-smi && cd /nemo_run/code && export PYTHONPATH=$PYTHONPATH:/nemo_run/code && python3 -m nemo_skills.inference.server.serve_vllm     --model /hf_models/openai/gpt-oss-120b     --num_gpus 1     --num_nodes 1     --port <SERVER_PORT>     --max-model-len 65536 --async-scheduling --tensor-parallel-size 1
