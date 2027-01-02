#!/usr/bin/env bash
# AReaL local launcher assigns 0,1,2 for SGLang and 3,6,7 for FSDP.
set -euo pipefail
umask 077
name=$1; seed=$2; n=$3
[[ "$name" =~ ^[a-z][a-z0-9_]+$ && "$seed" =~ ^(271000|271041|271097)$ && "$n" =~ ^(2|24)$ ]]
[[ "$CUDA_VISIBLE_DEVICES" == 0,1,2,3,6,7 ]]
export MODEL=/data/yu-agentic-rl/models/Qwen2.5-7B-Instruct
export PATH="$PWD/long/p422/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$PWD:$PWD/long/p423/pkgs:$PWD/long/p423/src051"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 RAY_ADDRESS=local
export SWANLAB_MODE=disabled WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=1 MAX_JOBS=4 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/long/p423/inductor"
export P423_STEPS="$n" P423_RUN="$PWD/results/p423/$name"
unset PYTORCH_CUDA_ALLOC_CONF VLLM_USE_V1 VLLM_ENABLE_V1_MULTIPROCESSING PYTHONHOME
test ! -e "$P423_RUN"
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p423_plan "$name" "$seed" "$n"
sha256sum -c results/long/inputs.sha256
mkdir "$P423_RUN"
cp "long/p423/jobs/$name/run.yaml" "$P423_RUN/config.yaml"
P423_TORCHRUN="$(command -v torchrun)"
export P423_TORCHRUN
[[ "$P423_TORCHRUN" == "$PWD/long/p422/venv/bin/torchrun" ]]
mkdir "$P423_RUN/bin"
install -m 700 experiments/p423_torchrun.sh "$P423_RUN/bin/torchrun"
export PATH="$P423_RUN/bin:$PATH"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 200 > "$P423_RUN/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
limit=115m
if [[ "$n" == 2 ]]; then limit=25m; fi
python3 experiments/guard.py timeout -k 20s "$limit" python3 -m experiments.p423_launcher experiments/p423_online.py --config "$PWD/long/p423/jobs/$name/run.yaml"
test -s "$P423_RUN/v$n/adapter_model.safetensors"
test "$(wc -l < "$P423_RUN/publish.jsonl")" -eq "$((n+1))"
test "$(wc -l < "$P423_RUN/scores.jsonl")" -eq "$((96*n))"
