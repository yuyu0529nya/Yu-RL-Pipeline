#!/usr/bin/env bash
# Match the existing six-card P0 actor and rollout settings, varying only the cap.
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONUNBUFFERED=1
arm=$1
cap=$2
export TRAIN_STEPS=${3:-24}
name=${4:-${arm}_${cap}}
export LONG_ROWS="$PWD/long/r2/$TRAIN_STEPS-271000.json"
sha256sum -c results/long/inputs.sha256
python3 -m experiments.r2_inputs "$TRAIN_STEPS" 271000 0
case "$arm" in
    base) opts=() ;;
    tuned) opts=(actor_rollout_ref.actor.fsdp_config.fsdp_size=2
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8) ;;
    *) exit 2 ;;
esac
bash experiments/run_verl_long.sh "results/p2/$name" \
  "data.max_response_length=$cap" \
  actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.enable_prefix_caching=true \
  actor_rollout_ref.rollout.enable_chunked_prefill=true \
  "trainer.save_freq=-1" 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]' "${opts[@]}"
