#!/usr/bin/env bash
set -euo pipefail
arm=$1
seed=$2
n=$3
name=$4
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
test "$arm" = verl || test "$arm" = yu
[[ $n = 200 || $n = 24 || $n = 3 ]]
export PYTHONUNBUFFERED=1
dir="results/p27/$name"
test ! -e "$dir"
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c results/long/inputs.sha256
if [[ "$n" = 200 ]];then python3 -m experiments.p27_plan lock;fi
python3 -c 'from experiments.r2_jobs import wait_for_gpus; wait_for_gpus()'
if [[ "$arm" = verl ]];then
    unset PYTORCH_CUDA_ALLOC_CONF
    export TRAIN_STEPS="$n" LONG_ROWS="$PWD/long/p27/$seed.json"
    extra=()
    if [[ "$name" == gradient ]]; then
        export R2_PROBES=24 P0_DUMP="$PWD/long/p27/shards"
        mkdir "$P0_DUMP"
        extra+=(actor_rollout_ref.model.external_lib=experiments.p0_observer)
    fi
    if [[ "$seed" != 271000 ]];then
        extra+=(actor_rollout_ref.rollout._target_=experiments.r2_seed.SeededRollout "+actor_rollout_ref.rollout.seed=$((seed-271000))")
    fi
    bash experiments/run_verl_long.sh "$dir" \
      "custom_reward_function.path=$PWD/experiments/p27_data.py" \
      data.custom_cls.path="$PWD/experiments/p27_data.py" data.max_prompt_length=1536 data.max_response_length=1280 actor_rollout_ref.actor.optim.lr=5e-5 actor_rollout_ref.rollout.enforce_eager=false \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
      actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
      actor_rollout_ref.rollout.enable_prefix_caching=true \
      actor_rollout_ref.rollout.enable_chunked_prefill=true \
      trainer.save_freq=20 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]' "${extra[@]}"
    test -s "$dir/global_step_$n/actor/lora_adapter/adapter_model.safetensors"
else
    export P23_MODE=fast P24_MODE=wide_3 P25_MODE=both PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    mkdir "$dir"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$dir/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    python3 experiments/guard.py python3 -um experiments.p27_yu "$dir" "$seed" "$n" 2>&1 | tee "$dir/console.log"
    test -s "$dir/v$n/adapter_model.safetensors"
fi
