#!/usr/bin/env bash
set -euo pipefail
dir=$1
[[ "$CUDA_VISIBLE_DEVICES" = 0,1,2,3,6,7 ]]
test ! -e "$dir"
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
cmd=()
if [[ "${P33_CAPTURE:-1}" = 1 ]]; then
    export NSYS_NVTX_PROFILER_REGISTER_ONLY=0
    cmd=(nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph --sample=none --cpuctxsw=none --capture-range=nvtx --nvtx-capture=p33_window --capture-range-end=stop --kill=none --output="$dir/session")
fi
python3 experiments/guard.py "${cmd[@]}" python3 -um experiments.p33_trace "$dir" 2>&1 | tee "$dir/console.log"
test -s "$dir/v4/adapter_model.safetensors"
test "$(wc -l < "$dir/steps.jsonl")" -eq 4
