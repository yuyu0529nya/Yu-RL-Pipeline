#!/usr/bin/env bash
set -euo pipefail
name=$1
n=$2
seed=$3
close=$4
mode=$5
shift 5
export DISPATCH_ROOT=results/r2
python3 -m experiments.r2_inputs "$n" "$seed" "$close"
if ((close)); then export MODEL="$PWD/long/r2/tool_stop"; fi
bash experiments/run_dispatch.sh "$name" --steps "$n" --mode "$mode" --graphs --logs --engine-rng --native-dense --seed "$seed" --engine-seed "$((seed-271000))" "$@"
