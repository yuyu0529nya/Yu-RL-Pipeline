#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?}" "${BASE:?}" "${CUDA_VISIBLE_DEVICES:?}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OFFLINE_OUT="${OUT:-outputs/six}/${1:-native}"
mkdir -p "$(dirname "$OFFLINE_OUT")"
mkdir "$OFFLINE_OUT"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$OFFLINE_OUT/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 experiments/guard.py python3 -m "experiments.${2:-six_vllm}"
