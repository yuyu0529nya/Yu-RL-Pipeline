#!/usr/bin/env bash
# Same 6-card 2048 workload as P2 safe, original adapter and per-request RNG.
set -euo pipefail
name=$1
mode=$2
export DISPATCH_ROOT=results/p23
export P23_MODE="$mode"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
python3 -m experiments.r2_inputs 24 271000 0
args=(--steps 24 --mode pool --graphs --logs --native-dense --share-mlp --seed 271000
      --engine-seed 0 --response-limit 2048 --fixed-order long/r2/24-271000.order
      --single-split --gemv --ordered --cancel-uniform --rank-only --drain-first)
if [[ "$mode" == base ]]; then
    bash experiments/run_dispatch.sh "$name" "${args[@]}"
else
    bash experiments/p23_dispatch.sh "$name" "${args[@]}"
fi
