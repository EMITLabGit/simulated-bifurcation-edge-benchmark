#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 -mcpu=native -shared -fPIC -o libtabu.so tabu_c.c
gcc -O3 -mcpu=native -shared -fPIC -o libt60.so t60.c
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
$NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libtabu_gpu.so tabu_gpu.cu
$NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libsbf.so sb_fused.cu
echo BUILD-OK
