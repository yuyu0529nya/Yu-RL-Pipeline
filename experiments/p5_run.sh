#!/usr/bin/env bash
# Run from a P3-4 GPU workspace. No global Ray or GPU cleanup.
set -euo pipefail
umask 077
: "${MODEL:?Set MODEL to the local Qwen2.5-7B-Instruct checkpoint}"
[[ "${CUDA_VISIBLE_DEVICES:-}" = 0,1,2,3,6,7 ]]
mode=$1
root=$2
shift 2
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export P23_MODE=fast P24_MODE=wide_3 P25_MODE=both PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset P28_OBSERVE P28_NATIVE P211_GPU_FRACTION
exec 9>>long/p211/queue.lock
flock -n 9 || { echo "GPU queue busy" >&2; exit 1; }
sha256sum -c results/long/inputs.sha256
for file in long/p211/mix.json long/p24/libbf16.so long/p25/libmma.so long/p34/lib{gate,vocab}.so; do
    test -s "$file"
done

launch() (
    local folder=$1 log=$2
    shift 2
    mkdir -p "$(dirname "$log")"
    ( set -C; : > "$log.log" )
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$log.gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    local rc=0
    date +%s.%N > "$log.start"
    python3 experiments/guard.py python3 -um experiments.p5_online "$folder" "$@" > "$log.log" 2>&1 || rc=$?
    date +%s.%N > "$log.end"
    echo "$rc" > "$log.exit"
    tail -n 4 "$log.log"
    return "$rc"
)

case "$mode" in
  paired)
    [[ $# -eq 0 ]]
    mkdir -p "$(dirname "$root")"
    mkdir "$root"
    launch "$root/control" "$root/control" --steps 6
    rc=0
    launch "$root/restart" "$root/fault" --steps 6 --fail-before-commit 4 || rc=$?
    [[ $rc = 86 && -f "$root/restart/attempt-001/interrupted-000004.json" ]] || exit 1
    launch "$root/restart" "$root/resume" --resume --steps 6
    ;;
  run|resume)
    args=()
    if [[ "$mode" = resume ]]; then args+=(--resume); fi
    launch "$root" "$root.$(date +%s%N)" "${args[@]}" "$@"
    ;;
  *) echo "Usage: bash experiments/p5_run.sh paired|run|resume OUTPUT [--steps N --seed S]" >&2; exit 2 ;;
esac
