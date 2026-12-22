#!/bin/bash
set -e
cd "$(dirname "$0")"
CPU=${CPUFLAG:--mcpu=native}
gcc -O3 $CPU -shared -fPIC -o libsa6.so sa6_c.c -lm
gcc -O3 $CPU -shared -fPIC -o libtabu.so tabu_c.c
echo BUILD-OK
