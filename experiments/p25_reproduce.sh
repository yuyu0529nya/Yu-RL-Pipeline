#!/usr/bin/env bash
# All training jobs take the same six physical devices and original P2 inputs.
set -euo pipefail
: "${MODEL:?}" "${CUDA_VISIBLE_DEVICES:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
case "${1:-train}" in
    train)
        test ! -e results/p25/base
        mkdir -p long/p25
        python3 -m experiments.r2_inputs 24 271000 0
        python3 -m experiments.p25_plan
        bash experiments/p24_build.sh
        bash experiments/p25_build.sh
        bash experiments/p25_job.sh base base
        bash experiments/p25_stage.sh micro search 1 2 3 4 5
        bash experiments/p25_job.sh tile tile
        bash experiments/p25_stage.sh gradient grad2
        bash experiments/p25_stage.sh prof prof base-a tile-a tile-b base-b base-c tile-c
        bash experiments/p25_stage.sh diagnose diag
        bash experiments/p25_stage.sh gradient grad3
        bash experiments/p25_stage.sh gradient grad4
        bash experiments/p25_queue.sh
        bash experiments/p25_stage.sh gradient all_groups
        ;;
    report) ;;
    *) echo 'Run train or report' >&2; exit 2;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p25_export
python3 -m experiments.p25_report
python3 -m experiments.p25_chart
(cd results/p25/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p25_verify
