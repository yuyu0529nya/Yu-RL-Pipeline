#!/usr/bin/env bash
# Native veRL 0.6.1. Preserve the P3-4 schedule, optimizer, rollout budget and scoring.
set -euo pipefail
dir=$1; rows=$2; engine_seed=$3; n=$4; shift 4
[[ "$CUDA_VISIBLE_DEVICES" == 0,1,2,3,6,7 && ! -e "$dir" ]]
[[ "$engine_seed" =~ ^[0-9]+$ && "$n" =~ ^[1-9][0-9]*$ ]]
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset P28_OBSERVE P28_NATIVE P211_GPU_FRACTION PYTORCH_CUDA_ALLOC_CONF
sha256sum -c results/long/inputs.sha256
export TRAIN_STEPS="$n" LONG_ROWS="$PWD/$rows"
extra=()
if [[ "$engine_seed" != 0 ]]; then
    extra+=(actor_rollout_ref.rollout._target_=experiments.r2_seed.SeededRollout "+actor_rollout_ref.rollout.seed=$engine_seed")
fi
bash experiments/run_verl_long.sh "$dir" \
  trainer.n_gpus_per_node=6 actor_rollout_ref.actor.fsdp_config.fsdp_size=3 \
  "custom_reward_function.path=$PWD/experiments/p27_data.py" \
  data.custom_cls.path="$PWD/experiments/p27_data.py" data.max_prompt_length=1536 data.max_response_length=1280 \
  actor_rollout_ref.actor.optim.lr=8e-5 actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
  actor_rollout_ref.actor.optim.min_lr_ratio=0.25 actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.42 actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.enable_prefix_caching=true actor_rollout_ref.rollout.enable_chunked_prefill=true \
  trainer.save_freq=20 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]' "${extra[@]}" "$@"
test -s "$dir/global_step_$n/actor/lora_adapter/adapter_model.safetensors"
test "$(wc -l < "$dir/scores.jsonl")" -eq "$((n*96))"
