#!/usr/bin/env bash
# Fresh processes and independent generation. Never replay frozen samples here.
set -euo pipefail
export DISPATCH_ROOT=results/p15
names=(det0 syn0 det41 det97)
flags=()
if [[ ${1:-det} == bat ]]; then
    names=(bat0 bsy0 bat41 bat97)
    flags=(--batch-rng)
fi
for name in "${names[@]}"; do
    mode=pool
    offset=${name:3}
    if [[ $name == syn0 || $name == bsy0 ]]; then mode=sync; fi
    test ! -e "$DISPATCH_ROOT/$name"
    bash experiments/run_dispatch.sh "$name" --steps 200 --mode "$mode" --graphs --logs \
        --native-dense --seed "$((271000+offset))" --engine-seed "$offset" \
        --corrected --share-mlp --single-split --gemv --ordered "${flags[@]}" > "long/p15/$name.log" 2>&1 || {
        echo 1 > "long/p15/$name.exit"
        exit 1
    }
    echo 0 > "long/p15/$name.exit"
    echo "finished $name"
done
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p15_stable "${1:-det}"
