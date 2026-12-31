#!/usr/bin/env bash
# Run on the six reserved L40S cards in the P2 environment.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
case "${1:-train}" in
train)
    test ! -e long/p27
    test ! -e results/p27
    mkdir -p long/p27 results/p27/report
    bash experiments/p24_build.sh
    bash experiments/p25_build.sh
    python3 -m experiments.p27_task
    python3 experiments/guard.py python3 -um experiments.p27_eval pilot >long/p27/pilot.log 2>&1
    python3 -um experiments.p27_queue
    ;;
report) ;;
*) echo "Use train or report" >&2;exit 2;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -um experiments.p27_report
python3 -m experiments.p27_chart
(cd results/p27/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p27_verify
