#!/usr/bin/env bash
# One guarded job per host, with independent P2-4 outputs and status.
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
name=${1:?job}
mode=${2:?mode}
export DISPATCH_ROOT=results/p25 P23_MODE=fast P24_MODE=wide_3 P25_MODE="$mode"
mkdir -p long/p25 results/p25/report
exec 9>long/p25/gpu.lock
flock -w 120 9
test ! -e "long/p25/$name.log"
test ! -e "long/p25/$name.exit"
python3 -c 'from experiments.r2_jobs import wait_for_gpus; wait_for_gpus()'
python3 -m experiments.r2_inputs 24 271000 0
args=(--steps 24 --mode pool --graphs --logs --native-dense --share-mlp --seed 271000
      --engine-seed 0 --response-limit 2048 --fixed-order long/r2/24-271000.order
      --single-split --gemv --ordered --cancel-uniform --rank-only --drain-first)
runner=experiments/p24_dispatch.sh
if [[ "$mode" != base ]]; then
    runner=experiments/p25_dispatch.sh
fi
status=0
bash "$runner" "$name" "${args[@]}" >"long/p25/$name.log" 2>&1 || status=$?
echo "$status" > "long/p25/$name.exit"
exit "$status"
