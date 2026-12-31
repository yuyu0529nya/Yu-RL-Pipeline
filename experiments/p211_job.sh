#!/usr/bin/env bash
# P2-11 and P3-1. Run once in a new directory, with the exact device list.
set -euo pipefail
arm=$1
seed=$2
n=$3
dir=$4
IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
world=${#devices[@]}
[[ "$arm" =~ ^(verl|yu|iid)$ && "$seed" =~ ^(271000|271041|271097)$ ]]
[[ "$world" =~ ^(1|2|4|6|8)$ && "$n" =~ ^(2|24|200)$ ]]
test ! -e "$dir"
case "$world" in 8) fsdp=4;; 6) fsdp=3;; *) fsdp="$world";; esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE P211_GPU_FRACTION
sha256sum -c results/long/inputs.sha256
if [[ "$arm" = verl ]];then
    unset PYTORCH_CUDA_ALLOC_CONF
    export TRAIN_STEPS="$n" LONG_ROWS="$PWD/long/p211/$seed.json"
    extra=()
    if [[ "$seed" != 271000 ]];then
        extra+=(actor_rollout_ref.rollout._target_=experiments.r2_seed.SeededRollout "+actor_rollout_ref.rollout.seed=$((seed-271000))")
    fi
    bash experiments/run_verl_long.sh "$dir" \
      trainer.n_gpus_per_node="$world" actor_rollout_ref.actor.fsdp_config.fsdp_size="$fsdp" \
      "custom_reward_function.path=$PWD/experiments/p27_data.py" \
      data.custom_cls.path="$PWD/experiments/p27_data.py" data.max_prompt_length=1536 data.max_response_length=1280 \
      actor_rollout_ref.actor.optim.lr=8e-5 actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
      actor_rollout_ref.actor.optim.min_lr_ratio=0.25 actor_rollout_ref.rollout.enforce_eager=false \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.42 actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
      actor_rollout_ref.rollout.enable_prefix_caching=true actor_rollout_ref.rollout.enable_chunked_prefill=true \
      trainer.save_freq=20 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]' "${extra[@]}"
    test -s "$dir/global_step_$n/actor/lora_adapter/adapter_model.safetensors"
else
    export P23_MODE=fast P24_MODE=wide_3 P25_MODE=both PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    mkdir "$dir"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$dir/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    python3 experiments/guard.py python3 -um experiments.p211_yu "$dir" "$seed" "$n" "$arm" 2>&1 | tee "$dir/console.log"
    test -s "$dir/v$n/adapter_model.safetensors"
fi
