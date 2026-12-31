#!/usr/bin/env bash
# P2-8 assumes a complete P2-7 workspace. No overwriting of training artifacts.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_NATIVE P28_OBSERVE
umask 077
case "${1:-train}" in
train)
    test ! -e long/p28
    test ! -e results/p28
    mkdir -p long/p28 results/p28/report
    bash experiments/p24_build.sh
    bash experiments/p25_build.sh
    python3 -m experiments.p28_data
    P28_MODES=stock,fast python3 experiments/guard.py python3 -um experiments.p28_probe
    python3 -um experiments.p28_queue preflight
    bash experiments/p28_job.sh verl 271000 3 trace
    P28_MODES=align,repeat python3 experiments/guard.py python3 -um experiments.p28_probe
    python3 -um experiments.p28_queue
    ;;
report) ;;
retest)
    python3 -m experiments.p28_plan
    python3 -m experiments.p28_verify
    python3 experiments/guard.py python3 -um experiments.p28_retest
    ;;
*) echo 'Use train, report or retest' >&2; exit 2;;
esac
python3 -m experiments.p28_plan
export CUDA_VISIBLE_DEVICES=''
if [[ ${1:-train} != retest ]]; then
    python3 -um experiments.p28_ablation
    python3 -um experiments.p28_report
fi
python3 -um experiments.p28_counts
python3 -um experiments.p28_trajectory
if [[ -d results/p28/retest/heldout ]]; then
    python3 -um experiments.p28_diagnostics
fi
python3 -m experiments.p28_chart
(cd results/p28/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p28_verify
