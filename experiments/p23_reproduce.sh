#!/usr/bin/env bash
# Reproduce in a clean P23 output tree on a copy of the P2 environment.
set -euo pipefail
: "${MODEL:?}" "${CUDA_VISIBLE_DEVICES:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
test -s results/p2/safe_2048/config.json
export PYTHONUNBUFFERED=1
mkdir -p long/p23 results/p23/report
exec 9>long/p23/gpu.lock
flock -n 9

run_p23_job() {
    local id="$1" status=0
    shift
    test ! -e "long/p23/$id.log"
    test ! -e "long/p23/$id.exit"
    python3 -c 'from experiments.r2_jobs import wait_for_gpus; wait_for_gpus()'
    "$@" >"long/p23/$id.log" 2>&1 || status=$?
    echo "$status" >"long/p23/$id.exit"
    if [[ "$status" != 0 ]]; then
        tail -16 "long/p23/$id.log" >&2
        exit "$status"
    fi
}

case "${1:-train}" in
    train)
        test ! -e results/p23/base
        python3 -m experiments.r2_inputs 24 271000 0
        python3 -m experiments.p23_plan
        run_p23_job base bash experiments/p23_run.sh base base
        run_p23_job micro python3 experiments/guard.py python3 -u -m experiments.p23_micro
        run_p23_job prof bash experiments/p23_prof.sh results/p23/prof base trim expand sample trim_sample fast
        python3 -m experiments.p23_select
        run_p23_job fast bash experiments/p23_run.sh fast fast
        run_p23_job trim bash experiments/p23_run.sh trim trim
        run_p23_job fast_b bash experiments/p23_run.sh fast_b fast
        run_p23_job base_b bash experiments/p23_run.sh base_b base
        ;;
    report) ;;
    *) echo "usage: bash experiments/p23_reproduce.sh [train|report]" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p23_select
python3 -m experiments.p23_profile_report
python3 -m experiments.p23_report base fast trim fast_b base_b
python3 -m experiments.p23_chart
(cd results/p23/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p23_verify
