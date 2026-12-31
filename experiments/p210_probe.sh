#!/usr/bin/env bash
# In a P2-10 workspace with all six endpoints present. No training launch.
set -euo pipefail
: "${MODEL:?Set MODEL to the same Qwen checkpoint used by training}"
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
dir=results/p210_probe
kind=${1-}
case "$kind" in
  digit) devices=(2 6) ;;
  strata)
    devices=(0 1 2 3 4 5 6 7)
    for rank in 0 1; do test "$(cat "$dir/digit_$rank.exit")" = 0; done
    python3 -c 'from experiments.p210_strata import digits; digits()'
    ;;
  *) echo "Choose digit or strata" >&2; exit 2 ;;
esac
mkdir -p "$dir"
for rank in "${!devices[@]}"; do
    test ! -e "$dir/${kind}_$rank.log"
    test ! -e "$dir/${kind}_$rank.exit"
done
pids=()
for rank in "${!devices[@]}"; do
    (
        export CUDA_VISIBLE_DEVICES="${devices[$rank]}" VLLM_PORT="$((37900+100*rank))"
        base="$dir/${kind}_$rank"
        date +%s > "$base.start"
        rc=0
        python3 experiments/guard.py python3 -um "experiments.p210_$kind" "$rank" > "$base.log" 2>&1 || rc=$?
        date +%s > "$base.end"
        echo "$rc" > "$base.exit"
        exit "$rc"
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
exit "$status"
