#!/usr/bin/env bash
# Run sequentially on one free L40S. Requires the SFT checkpoint from run.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?set MODEL to Qwen2.5-1.5B-Instruct}"
: "${VERL_SRC:?set VERL_SRC to the veRL v0.6.1 checkout}"
: "${SLIME_SRC:?set SLIME_SRC to the slime v0.2.0 checkout}"
BASE="${BASE:-outputs/benchmark}"
OUT="${OUT:-outputs/actors}"
export PYTHONPATH="$PWD:$VERL_SRC:$SLIME_SRC${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${ONE:-0}" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TORCH_COMPILE_DISABLE=1
args=(--model "$MODEL" --data "$BASE/encoded.json" --adapter "$BASE/dual-balanced-137/adapter" --out "$OUT")
test -f "$BASE/dual-balanced-137/adapter/adapter_model.safetensors"
test -f "$BASE/encoded.json"
mkdir "$OUT"
run_actor() {
    local module="$1"
    shift
    python3 experiments/guard.py python3 -u -m "experiments.$module" "${args[@]}" "$@"
}
run_actor actor_data
run_actor actor_bench --label updates --reps 3
run_actor actor_bench --label matched --reps 3 --arms full-1,verl-4,slime-4,full-4,selected-4,tree-4
run_actor actor_cycle
python3 experiments/actor_report.py "$OUT"
python3 experiments/actor_chart.py "$OUT"
