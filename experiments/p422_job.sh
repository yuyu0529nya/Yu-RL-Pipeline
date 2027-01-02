#!/usr/bin/env bash
# Upstream slime entry, FSDP, colocated SGLang. Isolate dependencies from veRL.
set -euo pipefail
umask 077
name=$1; seed=$2; n=$3
[[ "$name" =~ ^[a-z][a-z0-9_]+$ && "$seed" =~ ^(271000|271041|271097)$ && "$n" =~ ^(2|3|24)$ ]]
[[ "${CUDA_VISIBLE_DEVICES:-}" == "0,1,2,3,6,7" ]]
export SLIME_SRC="$PWD/../bench-1219/framework/s020"
export PYTHONPATH="$PWD:$SLIME_SRC" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PATH="$PWD/long/p422/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export MODEL=/data/yu-agentic-rl/models/Qwen2.5-7B-Instruct
export P422_STEPS="$n" P422_ADAPTER="$PWD/long/adapter" P422_ROWS="$PWD/long/p211/$seed.json"
export P422_RUN="$PWD/results/p422/$name" HF_MODULES_CACHE="$PWD/long/p422/hfmodules"
export RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 RAY_DISABLE_DOCKER_CPU_WARNING=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/long/p422/inductor"
unset PYTORCH_CUDA_ALLOC_CONF VLLM_USE_V1 VLLM_ENABLE_V1_MULTIPROCESSING PYTHONHOME
test "$(realpath "$(command -v python3)")" = "$(realpath long/p422/venv/bin/python3)"
engine=$((seed-271000))
args=(--train-backend fsdp --colocate --actor-num-nodes 1 --actor-num-gpus-per-node 6
      --num-gpus-per-node 6 --rollout-num-gpus 6 --rollout-num-gpus-per-engine 1
      --num-rollout "$n" --hf-checkpoint "$PWD/long/p422/qwen_qv"
      --prompt-data "$PWD/long/p422/prompts_$seed.jsonl" --input-key input --label-key label
      --custom-rm-path experiments.p422_data.score
      --rollout-batch-size 24 --over-sampling-batch-size 24 --n-samples-per-prompt 4
      --global-batch-size 96 --micro-batch-size 1 --gradient-checkpointing
      --advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.2 --kl-coef 0 --entropy-coef 0
      --lr 8e-5 --optimizer adam --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8
      --clip-grad 1 --weight-decay 0 --attn-implementation flash_attention_2
      --seed "$engine" --rollout-seed "$engine" --rollout-temperature 1 --rollout-top-p 1
      --rollout-top-k -1 --rollout-max-response-len 1280 --rollout-max-prompt-len 1536
      --router-health-check-endpoint /get_model_info
      --sglang-mem-fraction-static 0.45 --sglang-attention-backend triton
      --sglang-sampling-backend pytorch --sglang-cuda-graph-max-bs 32
      --sglang-max-running-requests 32 --sglang-context-length 2816)
if [[ "$name" == precheck ]]; then
    export CUDA_VISIBLE_DEVICES=""
    python3 -c 'from slime.utils.arguments import parse_args; a=parse_args(); assert a.router_health_check_endpoint=="/get_model_info" and a.train_backend=="fsdp" and a.rollout_num_gpus==6 and a.global_batch_size==96 and not a.rollout_shuffle and a.rollout_global_dataset and not a.use_critic and not a.use_kl_loss and not a.partial_rollout; print("Validated slime FSDP + SGLang arguments")' "${args[@]}"
    exit
fi
python3 -m experiments.p422_setup
sha256sum -c results/long/inputs.sha256
test ! -e "$P422_RUN"
mkdir "$P422_RUN"
printf '%s\n' "${args[@]}" >"$P422_RUN/arguments"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$P422_RUN/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
limit=90m
if [[ "$n" != 24 ]]; then limit=25m; fi
python3 experiments/guard.py timeout -k 20s "$limit" python3 -u online/slime020/train.py "${args[@]}"
test -s "$P422_RUN/v$n/adapter_model.safetensors"
test "$(wc -l < "$P422_RUN/publish.jsonl")" -eq "$((n+1))"
