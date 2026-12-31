#!/usr/bin/env bash
# Run from repository root with the same vLLM, CUDA and veRL environment as P2.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
case "${1:-train}" in
train)
    test ! -e long/p26
    test ! -e results/p26
    mkdir -p long/p26 results/p26/report
    bash experiments/p24_build.sh
    bash experiments/p25_build.sh
    python3 experiments/guard.py python3 -um experiments.p26_probe >long/p26/probe.log 2>&1
    python3 -m experiments.p26_plan prepare
    bash experiments/p26_job.sh verl 271041 2 pilot_v >long/p26/pilot_v.log 2>&1
    bash experiments/p26_job.sh yu 271041 2 pilot_y >long/p26/pilot_y.log 2>&1
    python3 -um experiments.p26_queue
    ;;
report) ;;
*) echo "Use train or report" >&2;exit 2;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p26_report
python3 -m experiments.p26_chart
(cd results/p26/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p26_verify
