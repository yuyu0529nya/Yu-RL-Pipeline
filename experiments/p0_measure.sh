#!/usr/bin/env bash
set -euo pipefail
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true VLLM_NO_USAGE_STATS=1 VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$1" in
gradients)
 CUDA_VISIBLE_DEVICES='' python3 -m experiments.p0_shards
 python3 experiments/guard.py python3 -m torch.distributed.run --standalone --nproc-per-node 6 --module experiments.p0_grad
 ;;
greedy|nll|greedy_more|nll_more)
 python3 experiments/guard.py python3 -u -m experiments.p0_eval "$1"
 ;;
*) exit 2;;
esac
