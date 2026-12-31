#!/usr/bin/env bash
# Sequential reproduction on a dedicated two-card L40S host.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DS:?absolute path to distill_ds_114.jsonl}"
: "${MODEL:?path to Qwen2.5-1.5B-Instruct}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
OUT="${OUT:-outputs/reproduction}"
ONE="${ONE:-0}"
PAIR="${PAIR:-0,1}"
mkdir -p "$OUT"
python3 experiments/prepare.py "$DS" "$MODEL" "$OUT/encoded.json"
for seed in 137 241; do
    for variant in single-all single-selected dual-selected dual-balanced; do
        launcher=(python3)
        gpus="$ONE"
        if [[ $variant == dual-* ]]; then
            gpus="$PAIR"
            launcher+=(-m torch.distributed.run --standalone --nproc-per-node=2)
        fi
        CUDA_VISIBLE_DEVICES="$gpus" python3 experiments/guard.py "${launcher[@]}" experiments/train.py \
            --model "$MODEL" --data "$OUT/encoded.json" --mode "${variant#*-}" --seed "$seed" \
            --out "$OUT/$variant-$seed" --save
    done
done
for seed in 137 241 353; do
    for variant in router compact; do
        flags=()
        arms=(sft binary shaped gated)
        if [[ $variant == compact ]]; then
            flags+=(--compact)
            arms=(sft gated)
        fi
        for arm in "${arms[@]}"; do
            CUDA_VISIBLE_DEVICES="$ONE" python3 experiments/guard.py python3 experiments/router.py \
                --model "$MODEL" --data "$DS" --arm "$arm" --seed "$seed" \
                --out "$OUT/$variant/$arm-$seed" "${flags[@]}"
        done
    done
done
python3 experiments/report.py "$OUT"
if [[ -n "${ARCHIVE:-}" ]]; then
    python3 experiments/transfer.py --archive "$ARCHIVE" --test "$OUT/transfer.jsonl"
    for variant in router compact; do
        CUDA_VISIBLE_DEVICES="$ONE" python3 experiments/guard.py python3 experiments/transfer.py \
            --model "$MODEL" --data "$DS" --mode "$variant" --test "$OUT/transfer.jsonl" --root "$OUT"
    done
    python3 experiments/report.py "$OUT"
    python3 experiments/chart.py "$OUT"
fi
