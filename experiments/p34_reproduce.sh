#!/usr/bin/env bash
# Assumes the original P3-2 environment, inputs, implementations and fresh
# output folders. The launcher locks the shared queue for each individual job.
set -euo pipefail
: "${MODEL:?Set MODEL to the Qwen checkpoint}"
[[ "$CUDA_VISIBLE_DEVICES" == "0,1,2,3,6,7" ]]
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
mkdir -p long/p34 long/p211 results/p34/report
bash experiments/p34_build.sh
python3 -um experiments.p34_plan base_a
python3 - <<'PY'
from experiments.p34_control import execute
execute("trace", ["bash","experiments/p33_job.sh","results/p34/trace"])
PY
if [[ ! -f results/p34/trace/session.sqlite ]]; then
    nsys export --type sqlite --output results/p34/trace/session.sqlite results/p34/trace/session.nsys-rep
fi
python3 -m experiments.p33_nsys results/p34/trace
python3 -um experiments.p34_probe vocab vocab scan
python3 -um experiments.p34_probe sample sample mlp,head,q,o,kv,sdpa,sdq
python3 -um experiments.p34_plan verl_a ref_a gather_a overlap_a
python3 -um experiments.p34_probe tiles sample mlp,sdpa+head,span,span+head
python3 -um experiments.p34_probe gate gate scan
python3 -um experiments.p34_plan verl_b
python3 -um experiments.p34_probe sharing sample mlp,shared+head,sdpa+head
python3 -um experiments.p34_plan decode_a
python3 -um experiments.p34_probe replay all mlp,shared+head,sdpa+head
python3 -m experiments.p33_export trace sample tiles sharing replay
python3 - <<'PY'
import csv
from experiments.p34_plan import TRAIN
from experiments.p34_control import ROOT
with (ROOT/"report/gradients.csv").open() as f:
    selected = [r for r in csv.DictReader(f) if r["mode"]==TRAIN and r["source"]=="replay"]
assert len(selected)==477 and all(int(r["mismatch"])==0 for r in selected)
PY
python3 -um experiments.p34_plan verl_c combo_a train_a fast_a fast_b base_b base_c fast_c
python3 -um experiments.p34_eval quality
python3 -um experiments.p34_eval reverse
python3 -um experiments.p34_export
# Copy only results/p34/report to a full checkout for the CPU replay.
