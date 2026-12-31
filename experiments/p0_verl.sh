#!/usr/bin/env bash
set -euo pipefail
export LONG_ROWS="$PWD/results/p0/rows.json" TRAIN_STEPS=104 P0_DUMP="$PWD/long/p0-shards"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
sha256sum -c results/long/inputs.sha256
python3 -m experiments.p0_plan
mkdir "$P0_DUMP"
bash experiments/run_verl_long.sh results/p0/verl \
  actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.enable_prefix_caching=true \
  actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.model.external_lib=experiments.p0_observer \
  trainer.save_freq=24 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]'
