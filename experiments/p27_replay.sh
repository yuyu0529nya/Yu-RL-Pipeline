#!/usr/bin/env bash
set -euo pipefail
test "$CUDA_VISIBLE_DEVICES" = 0,1,3,4,5,7
python3 -c 'from experiments.r2_jobs import wait_for_gpus;wait_for_gpus()'
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 experiments/guard.py python3 -m torch.distributed.run --standalone --nproc_per_node=6 -m experiments.p27_grad
