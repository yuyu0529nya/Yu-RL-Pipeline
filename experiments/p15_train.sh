#!/usr/bin/env bash
set -euo pipefail
export DISPATCH_ROOT=results/p15
mkdir -p long/p15 "$DISPATCH_ROOT"
for offset in 0 41 97; do
    name="mix$offset"
    test ! -e "$DISPATCH_ROOT/$name"
    bash experiments/run_dispatch.sh "$name" --steps 200 --mode pool --graphs --logs \
        --engine-rng --native-dense --seed "$((271000+offset))" --engine-seed "$offset" \
        --corrected --share-mlp > "long/p15/$name.log" 2>&1 || {
        echo 1 > "long/p15/$name.exit"
        exit 1
    }
    echo 0 > "long/p15/$name.exit"
    echo "finished $name"
done
