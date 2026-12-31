#!/usr/bin/env bash
set -euo pipefail
mkdir -p long/p34
out=long/p34/libvocab.so
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC \
  experiments/p34_vocab.cu -o "$out.$$.tmp"
mv "$out.$$.tmp" "$out"
out=long/p34/libgate.so
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC \
  experiments/p34_gate.cu -o "$out.$$.tmp"
mv "$out.$$.tmp" "$out"
