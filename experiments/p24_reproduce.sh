#!/usr/bin/env bash
# Run from the same server checkout as P2-3. Never overwrite a training job.
set -euo pipefail
: "${MODEL:?}" "${CUDA_VISIBLE_DEVICES:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
mkdir -p long/p24 results/p24/report
# The monitoring child may still hold the inherited lock briefly after exit.
run_training() {
    flock -w 120 long/p24/gpu.lock true
    bash experiments/p24_job.sh "$@"
}
run_probe() {
    flock -w 120 long/p24/gpu.lock true
    bash experiments/p24_stage.sh "$@"
}
case "${1:-train}" in
  train)
    test ! -e results/p24/base
    python3 -m experiments.r2_inputs 24 271000 0
    python3 -m experiments.p24_plan
    run_training base base
    run_probe tree
    bash experiments/p24_build.sh
    run_probe codec
    run_probe prof prof base-a gate_5-a both_3-a both_3-b gate_5-b base-b
    run_probe micro micro 0 3 5 8
    run_probe prof wideprobe wide_3-a base-a wide_3-b base-b wide_3-c base-c
    bash experiments/p24_reproduce.sh paired
    exit 0
    ;;
  paired)
    python3 -m experiments.p24_select
    if [[ -f long/p24/share.exit ]]; then
        test "$(cat long/p24/share.exit)" = 0
        test -s results/p24/share/valid.json
    else
        run_training share share
    fi
    run_training wide wide_3
    run_training wide_b wide_3
    run_training base_b base
    ;;
  report) ;;
  *) echo 'Usage: bash experiments/p24_reproduce.sh [train|paired|report]' >&2; exit 2;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p24_report
python3 -m experiments.p24_export
python3 -m experiments.p24_chart
(cd results/p24/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p24_verify
