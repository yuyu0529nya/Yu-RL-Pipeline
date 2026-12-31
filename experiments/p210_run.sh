#!/usr/bin/env bash
# Run from the same six-card workspace as P2-9, after collecting the earlier jobs.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}"
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
export OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE
umask 077
case "${1:-train}" in
train)
    test ! -e long/p210
    mkdir -p long/p210 results/p210/report
    CUDA_VISIBLE_DEVICES='' python3 -um experiments.p210_data
    python3 -m experiments.p210_replay
    CUDA_VISIBLE_DEVICES='' python3 -um experiments.p210_source
    python3 -m experiments.p210_plan
    bash experiments/p210_job.sh yu 271000 2 smoke_yu
    python3 -um experiments.p210_queue
    ;;
resume) test -s results/p210/report/protocol.json && test -s results/p210/smoke_yu/v2/adapter_model.safetensors || exit 1
    python3 -um experiments.p210_queue ;;
report) test -s results/p210/report/protocol.json ;;
*) echo "Use train, resume or report" >&2; exit 2 ;;
esac
python3 -m experiments.p210_plan
export CUDA_VISIBLE_DEVICES=''
python3 -um experiments.p210_training
python3 -um experiments.p210_report
python3 -um experiments.p210_verify
