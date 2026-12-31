#!/usr/bin/env bash
set -euo pipefail
export SLIME_OUT="$PWD/$1" LONG_ROWS="${LONG_ROWS:-$PWD/results/long/rows.json}"
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
src="${SLIME_WORK:-$PWD/long/current-s}"
export PYTHONPATH="$src:$PYTHONPATH"
mkdir "$SLIME_OUT"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$SLIME_OUT/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 experiments/guard.py python3 -u "$src/train.py" 2>&1 | tee "$SLIME_OUT/console.log"
grep -oE 'SLIME_GRAD [0-9e.+-]+' "$SLIME_OUT/console.log" > "$SLIME_OUT/grads.txt"
test "$(wc -l < "$SLIME_OUT/steps.jsonl")" -eq "${SLIME_STEPS:-8}"
test "$(wc -l < "$SLIME_OUT/weights.txt")" -eq "$((${SLIME_STEPS:-8}+1))"
