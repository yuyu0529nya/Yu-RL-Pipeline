#!/usr/bin/env bash
# Run from a fresh P1.5 output area with completed P0/P1 inputs. See docs/p15.md.
set -euo pipefail
: "${MODEL:?}" "${P0_DATA:?}" "${CUDA_VISIBLE_DEVICES:?}"
export DISPATCH_ROOT=results/p15
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 OMP_NUM_THREADS=1
mkdir -p long/p15 "$DISPATCH_ROOT/report"
cpu() { local module=$1; shift; CUDA_VISIBLE_DEVICES='' python3 -m "experiments.$module" "$@"; }
guarded() { python3 experiments/guard.py python3 -u -m "$@"; }
dispatch_trial() {
    local name=$1 steps=$2
    shift 2
    bash experiments/run_dispatch.sh "$name" --steps "$steps" --mode pool --graphs --logs \
        --engine-rng --native-dense --seed 271000 --engine-seed 0 "$@" >"long/p15/$name.log" 2>&1
}
stage_one() {
    bash experiments/p15_train.sh
    cpu p15_stats
    dispatch_trial locked 200 --lock-design "$DISPATCH_ROOT/mix0/steps.jsonl" --ipc-allocator
    cpu p15_lock
}
stage_two() {
    local probe=(--corrected --share-mlp --probe-order)
    dispatch_trial order 32 "${probe[@]}"
    cpu p15_check order
    dispatch_trial atomicfree 32 "${probe[@]}" --single-split
    cpu p15_check atomicfree
    guarded experiments.p15_shrink
    dispatch_trial gemv 32 "${probe[@]}" --single-split --gemv
    cpu p15_check gemv
    bash experiments/p15_stable.sh det
    bash experiments/p15_stable.sh bat
}
stage_three() {
    cpu p15_air
    guarded torch.distributed.run --standalone --nproc_per_node=6 -m experiments.p15_sft
    guarded experiments.p15_eval run
    cpu p15_report
    guarded experiments.p15_prefix greedy
    cpu p15_prefix report
    guarded experiments.p15_nll nll
    cpu p15_nll report
    cpu p15_breakdown
    cpu p15_inventory
    cpu p15_chart
    (cd "$DISPATCH_ROOT/report" && sha256sum *.csv *.json *.gz *.svg > checks.sha256)
    cpu p15_verify
}
case "${1:-}" in
    1) stage_one ;;
    2) stage_two ;;
    3) stage_three ;;
    all) stage_one; stage_two; stage_three ;;
    *) echo 'Select 1, 2, 3, or all' >&2; exit 2 ;;
esac
