#!/usr/bin/env bash
# Uniform, one-policy GRPO. Only the response cap and optional scheduler change.
set -euo pipefail
arm=$1
cap=$2
n=${3:-24}
name=${4:-${arm}_${cap}}
export DISPATCH_ROOT=results/p2
opts=(--single-split --gemv --ordered)
case "$arm" in
    yu) ;;
    gate) opts+=(--cancel-uniform) ;;
    drain) opts+=(--drain-first) ;;
    rank) opts+=(--cancel-uniform --rank-only) ;;
    safe) opts+=(--cancel-uniform --rank-only --drain-first) ;;
    both) opts+=(--cancel-uniform --drain-first) ;;
    *) exit 2 ;;
esac
python3 -m experiments.r2_inputs "$n" 271000 0
bash experiments/run_dispatch.sh "$name" --steps "$n" --mode pool --graphs --logs \
  --native-dense --share-mlp --seed 271000 --engine-seed 0 --response-limit "$cap" \
  --fixed-order "long/r2/$n-271000.order" "${opts[@]}"
