#!/usr/bin/env bash
# A full replay starts in the original P3-4 environment with the same source inputs.
set -euo pipefail
umask 077
: "${MODEL:?Qwen2.5-7B-Instruct directory required}"
: "${VERL_SRC:?veRL 0.6.1 source directory required}"
[[ "$CUDA_VISIBLE_DEVICES" == 0,1,2,3,6,7 ]]
[[ "$(cat "$VERL_SRC/verl/version/version")" == 0.6.1 ]]
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE P211_GPU_FRACTION
case "${1:-all}" in
  all)
    python3 -um experiments.p421_queue
    python3 -um experiments.p421_search
    ;;
  after)
    driver=$2
    [[ "$driver" =~ ^[a-z0-9_]+$ ]]
    while [[ ! -s "long/p421/$driver.rc" ]]; do
      kill -0 "$(cat "long/p421/$driver.pid")" || { echo "Missing driver exit record"; exit 1; }
      sleep 10
    done
    [[ "$(cat "long/p421/$driver.rc")" == 0 ]]
    ;;
  *) exit 2;;
esac
python3 -um experiments.p421_eval
python3 -um experiments.p421_replay
