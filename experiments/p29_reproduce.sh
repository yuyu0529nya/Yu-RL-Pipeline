#!/usr/bin/env bash
# P2-9 builds on a complete P2-8 workspace, not on a local CSV-only export.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE
umask 077
case "${1:-train}" in
train)
    test ! -e long/p29
    test ! -e results/p29
    mkdir -p long/p29 results/p29/report
    bash experiments/p24_build.sh
    bash experiments/p25_build.sh
    CUDA_VISIBLE_DEVICES='' python3 -m experiments.p29_data
    for mode in probe_single probe_stock; do
        python3 experiments/guard.py python3 -um experiments.p29_eval "$mode"
    done
    echo 0 > long/p29/probe.exit
    for arm in yu stock; do
        bash experiments/p29_job.sh "$arm" 271000 2 "smoke_$arm"
    done
    python3 -um experiments.p29_queue
    ;;
resume)
    test -f results/p29/report/protocol.json
    python3 -um experiments.p29_queue
    ;;
report) test -f results/p29/report/protocol.json ;;
*) echo 'Use train, resume or report' >&2; exit 2 ;;
esac
python3 -m experiments.p29_plan
export CUDA_VISIBLE_DEVICES=''
python3 -um experiments.p29_training all
python3 -um experiments.p29_export
python3 -m experiments.p29_breakdown
python3 -m experiments.p29_chart
(cd results/p29/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p29_verify
