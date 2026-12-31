#!/usr/bin/env bash
set -euo pipefail
dir="$PWD/${DISPATCH_ROOT:-results/dispatch}/$1"
shift
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c results/long/inputs.sha256
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$dir/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 experiments/guard.py python3 -u -m experiments.p25_main "$dir" "$@" 2>&1 | tee "$dir/console.log"
test -s "$dir/valid.json"
