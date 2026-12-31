#!/usr/bin/env bash
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
arm=$1
export TRAIN_STEPS=$2
seed=$3
close=$4
probe=$5
save=$6
shift 6
export PYTHONUNBUFFERED=1
sha256sum -c results/long/inputs.sha256
python3 -m experiments.r2_inputs "$TRAIN_STEPS" "$seed" "$close"
export LONG_ROWS="$PWD/long/r2/$TRAIN_STEPS-$seed.json"
opts=()
if [[ "$seed" != 271000 ]]; then
  opts+=(actor_rollout_ref.rollout._target_=experiments.r2_seed.SeededRollout "+actor_rollout_ref.rollout.seed=$((seed-271000))")
fi
if ((close)); then export MODEL="$PWD/long/r2/tool_stop"; fi
if ((probe)); then
  export R2_PROBES=$TRAIN_STEPS P0_DUMP="$PWD/long/r2/$arm-shards"
  mkdir "$P0_DUMP"
  opts+=(actor_rollout_ref.model.external_lib=experiments.p0_observer)
fi
bash experiments/run_verl_long.sh "results/r2/$arm" \
  actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.42 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.enable_prefix_caching=true \
  actor_rollout_ref.rollout.enable_chunked_prefill=true \
  "trainer.save_freq=$save" 'actor_rollout_ref.actor.checkpoint.save_contents=[extra]' "${opts[@]}" "$@"
