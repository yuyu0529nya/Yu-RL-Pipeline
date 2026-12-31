#!/usr/bin/env bash
# Optional sixth run. Keep primary jobs and selection intact.
set -euo pipefail
test "$(cat long/p24/base_b.exit)" = 0
python3 -m experiments.p24light
flock -w 120 long/p24/gpu.lock true
bash experiments/p24_job.sh light gate_5
cp results/p24/light_plan.json results/p24/report/supplement.json
bash experiments/p24_reproduce.sh report
