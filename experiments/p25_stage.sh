#!/usr/bin/env bash
# Isolated probes. Every subprocess inherits either six reserved cards or a subset.
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
mkdir -p long/p25
exec 9>long/p25/gpu.lock
flock -w 120 9
python3 -c 'from experiments.r2_jobs import wait_for_gpus; wait_for_gpus()'
python3 experiments/guard.py python3 -u -m "experiments.p25_${1:?stage}" "${@:2}"
