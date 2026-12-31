#!/usr/bin/env bash
# One job per node at a time. Use a fresh results/p1 and long/p1.
set -euo pipefail
export DISPATCH_ROOT=results/p1
mkdir -p long/p1 "$DISPATCH_ROOT"
launch() {
    local job="$1" n="$2" offset="$3"
    shift 3
    test ! -e "$DISPATCH_ROOT/$job" && test ! -e "long/p1/$job.log" || exit 1
    bash experiments/run_dispatch.sh "$job" --steps "$n" --mode pool --graphs --logs \
      --engine-rng --native-dense --seed "$((271000+offset))" --engine-seed "$offset" "$@" \
      > "long/p1/$job.log" 2>&1 || { echo 1 > "long/p1/$job.exit"; exit 1; }
    echo 0 > "long/p1/$job.exit"
}
case "$1" in
    short)
        launch ref 24 0
        launch shared 24 0 --share-mlp --shared-probes
        launch alloc 24 0 --ipc-allocator
        python3 -m experiments.p1_stats short ;;
    long)
        python3 -m experiments.p1_stats short
        for offset in 0 41 97; do
            launch "ipc$offset" 200 "$offset" --share-mlp
        done
        python3 -m experiments.p1_stats long ;;
    prefix)
        for mode in greedy nll; do
            python3 experiments/guard.py python3 -u -m experiments.p1_prefix "$mode"
        done
        python3 -m experiments.p1_prefix report ;;
    *) echo 'use short | long | prefix'; exit 2 ;;
esac
