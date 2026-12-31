#!/usr/bin/env bash
# Same launch and monitoring boundaries as the P3-1 Yu arm.
set -euo pipefail
dir=$1
seed=$2
n=$3
projection=$4
schedule=$5
kernel=$6
[[ "$CUDA_VISIBLE_DEVICES" = 0,1,2,3,6,7 ]]
[[ "$seed" =~ ^(271000|271041|271097)$ && "$n" =~ ^(2|24)$ ]]
test ! -e "$dir"
if [[ "$projection" == native && "$schedule" == legacy && "$kernel" == dense ]];then
    exec bash experiments/p211_job.sh yu "$seed" "$n" "$dir"
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE P211_GPU_FRACTION
sha256sum -c results/long/inputs.sha256
export P23_MODE=fast P24_MODE=wide_3 P25_MODE=both PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir "$dir"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$dir/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 experiments/guard.py python3 -um experiments.p32_yu "$dir" "$seed" "$n" "$projection" "$schedule" "$kernel" 2>&1 | tee "$dir/console.log"
test -s "$dir/v$n/adapter_model.safetensors"
