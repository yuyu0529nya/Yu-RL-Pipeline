#!/usr/bin/env bash
# From the project root, in the six-GPU training environment with P0 inputs.
set -euo pipefail
: "${MODEL:?}" "${VERL_SRC:?}" "${CUDA_VISIBLE_DEVICES:?}"
test -s results/long/inputs.sha256
test -s long/adapter/adapter_model.safetensors
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 RAY_ADDRESS=local OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

case "${1:-train}" in
    train)
        # FSDP 2 and microbatch 4 at 2048. Do not repeat the failed 8-way microbatch.
        python3 -m experiments.p2_matrix mesh
        python3 -m experiments.p2_sched
        ;;
    report) ;;
    *) echo "usage: bash experiments/p2_run.sh [train|report]" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p2_report
python3 -m experiments.p2_shadow yu_256 yu_512 yu_1024 yu_2048
python3 -m experiments.p2_sched report
python3 -m experiments.p2_evidence
python3 -m experiments.p2_chart
(cd results/p2/report && sha256sum *.csv *.json *.svg > checks.sha256)
python3 -m experiments.p2_verify
