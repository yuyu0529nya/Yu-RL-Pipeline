#!/usr/bin/env bash
set -euo pipefail
export LONG_ROWS="$PWD/results/framework24/rows.json" TRAIN_STEPS=24
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c results/long/inputs.sha256
python3 -m experiments.framework_plan
case "$1" in
verl)
  bash experiments/run_verl_long.sh results/framework24/verl \
   actor_rollout_ref.rollout.enforce_eager=false \
   actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
   actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
   actor_rollout_ref.rollout.enable_prefix_caching=true \
   actor_rollout_ref.rollout.enable_chunked_prefill=true
  ;;
slime)
  export SLIME_WORK="$PWD/long/fw/slime-src"
  mkdir -p "$PWD/long/fw"
  python3 experiments/long_slime_patch.py "$SLIME_SRC" "${SLIME_TRAIN:-$SLIME_SRC/train.py}" "$SLIME_WORK"
  unset PYTORCH_CUDA_ALLOC_CONF SLIME_EVAL
  SLIME_STEPS=24 SLIME_MICRO=4 SLIME_SLEEP=1 SLIME_GRAPHS=1 SLIME_GPU_FRACTION=0.42 \
    bash experiments/run_slime_long.sh results/framework24/slime
  ;;
yu)
  DISPATCH_ROOT=results/framework24 bash experiments/run_dispatch.sh yu \
    --mode pool --graphs --logs --engine-rng --fixed-order results/framework24/order.json
  ;;
*) exit 2;;
esac
