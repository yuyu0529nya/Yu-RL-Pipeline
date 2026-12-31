#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == uniform && ! -s results/p0/matched.jsonl ]]; then
  P0_MATCH=1 bash experiments/p0_measure.sh gradients >long/p0/matched.log 2>&1
fi
export DISPATCH_ROOT=results/p0
python3 -m experiments.p0_plan
case "$1" in
uniform) opts=(--fixed-order results/p0/order.json);;
projected) opts=(--native-dense --answer-head --fixed-order results/p0/order.json);;
dense) opts=(--native-dense --fixed-order results/p0/order.json);;
priority) opts=(--adaptive --max-visits 52);;
corrected) opts=(--corrected);;
*) exit 2;;
esac
bash experiments/run_dispatch.sh "$1" --steps 104 --mode pool --graphs --logs --engine-rng "${opts[@]}"
