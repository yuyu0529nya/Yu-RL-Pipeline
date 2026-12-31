#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?directory with encoded.json and results/dual-balanced-137}"
: "${MODEL:?}" "${CUDA_VISIBLE_DEVICES:?}"
export PYTHONPATH="$PWD:${VERL_SRC:?}:${SLIME_SRC:?}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TORCH_COMPILE_DISABLE=1
IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
out=${OUT:-outputs/six}/$1
mkdir -p "$(dirname "$out")"
mkdir "$out"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
module=$2
shift 2
python3 experiments/guard.py python3 -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
    --module "experiments.$module" --model "$MODEL" --adapter "$BASE/results/dual-balanced-137/adapter" \
    --data "$BASE/encoded.json" --out "$out" "$@"
