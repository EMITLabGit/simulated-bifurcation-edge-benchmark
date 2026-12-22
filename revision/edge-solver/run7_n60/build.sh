#!/bin/bash
set -e
cd "$(dirname "$0")"
gcc -O3 ${CPUFLAG:--mcpu=native} -shared -fPIC -o libn60.so n60c.c -lm
gcc -O3 ${CPUFLAG:--mcpu=native} -shared -fPIC -o libsa6.so sa6_c.c -lm
echo BUILD-OK
