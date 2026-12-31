#!/usr/bin/env bash
set -euo pipefail
mkdir -p long/p25
# Simple C ABI, no build system or global installation needed.
out=long/p25/libmma.so
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC \
  -Xptxas=-v experiments/p25_mma.cu -o "$out.$$.tmp"
mv "$out.$$.tmp" "$out"
