#!/bin/bash
set -e
cd "$(dirname "$0")"
CPU=${CPUFLAG:--mcpu=native}
gcc -O3 $CPU -shared -fPIC -o libsa6.so sa6_c.c -lm
gcc -O3 $CPU -shared -fPIC -o libtabu.so tabu_c.c
echo CPU-BUILD-OK
if [ -z "${NOGPU:-}" ]; then
  NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
  $NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libtabu_gpu.so tabu_gpu.cu && echo GPU-BUILD-OK
fi
