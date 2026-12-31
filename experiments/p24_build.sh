#!/usr/bin/env bash
set -euo pipefail
mkdir -p long/p24
# Simple C ABI, no build system or global installation needed.
out=long/p24/libbf16.so
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC \
  -Xptxas=-v experiments/p24_gemv.cu -o "$out.$$.tmp"
mv "$out.$$.tmp" "$out"
