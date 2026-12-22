#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -mcpu=native -shared -fPIC -o libtabu.so tabu_c.c
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
$NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libtabu_gpu.so tabu_gpu.cu
echo BUILD-OK
