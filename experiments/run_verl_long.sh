#!/usr/bin/env bash
set -euo pipefail
dir="$PWD/$1"
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
export LONG_ROWS="${LONG_ROWS:-$PWD/results/long/rows.json}" LONG_SCORES="$dir/scores.jsonl"
export VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 HYDRA_FULL_ERROR=1
export RAY_ADDRESS=local VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export RAY_DEDUP_LOGS=1 RAY_DISABLE_DOCKER_CPU_WARNING=1
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$dir/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
shift
python3 experiments/guard.py python3 -m verl.trainer.main_ppo \
 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
 data.train_files="$LONG_ROWS" data.val_files="$LONG_ROWS" \
 data.custom_cls.path="$PWD/experiments/long_data.py" data.custom_cls.name=Calls \
 data.train_batch_size=24 data.max_prompt_length=768 data.max_response_length=256 \
 data.shuffle=false data.dataloader_num_workers=0 \
 custom_reward_function.path="$PWD/experiments/long_data.py" custom_reward_function.name=compute_score \
 actor_rollout_ref.model.path="$MODEL" actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 \
 actor_rollout_ref.model.lora_adapter_path="$PWD/long/adapter" \
 +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
 actor_rollout_ref.model.enable_gradient_checkpointing=true actor_rollout_ref.model.use_remove_padding=false \
 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 actor_rollout_ref.actor.use_torch_compile=false \
 actor_rollout_ref.actor.ppo_mini_batch_size=24 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.optim.weight_decay=0 \
 actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0 \
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.mode=sync actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
 actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.gpu_memory_utilization=0.46 \
 actor_rollout_ref.rollout.max_num_seqs=32 actor_rollout_ref.rollout.enforce_eager=true \
 actor_rollout_ref.rollout.ignore_eos=false actor_rollout_ref.rollout.temperature=1.0 \
 actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=true \
 actor_rollout_ref.actor.fsdp_config.fsdp_size=3 actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
 trainer.n_gpus_per_node=6 trainer.nnodes=1 trainer.total_epochs=1 trainer.total_training_steps="${TRAIN_STEPS:-8}" \
 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
 trainer.balance_batch=false 'trainer.logger=[console]' trainer.default_local_dir="$dir" \
 ray_kwargs.ray_init.num_cpus=32 +ray_kwargs.ray_init.include_dashboard=false \
 +ray_kwargs.ray_init.object_store_memory=4294967296 \
 hydra.run.dir="$dir/hydra" "$@" 2>&1 | tee "$dir/console.log"

grep -oE 'step:[0-9]+ - .*training/global_step:.*' "$dir/console.log" > "$dir/steps.txt"
cp "$dir/hydra/.hydra/overrides.yaml" "$dir/overrides.yaml"
test "$(wc -l < "$dir/steps.txt")" -eq "${TRAIN_STEPS:-8}"
