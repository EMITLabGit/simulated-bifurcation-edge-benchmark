#!/usr/bin/env bash
# Tabu MIMO detection on the Jetson: BER (CPU ref), GPU==CPU check, full-slot GPU throughput, 6-core CPU, latency.
# About 5-10 min. Usage: bash run_mimo_tabu.sh   -> results_tabu/ and mimo_tabu_results.tgz
set -uo pipefail
cd "$(dirname "$0")"; OUT=results_tabu; mkdir -p $OUT; exec > >(tee -a $OUT/run.log) 2>&1
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}; PY=${PY:-python3}
echo "== $(date) host=$(hostname)"; nvpmodel -q 2>/dev/null | head -2
$NVCC -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o tabu_mimo tabu_mimo.cu || exit 1
for c in "q16 qpsk 16 16 10 273 144 32" "q32 qpsk 32 32 10 273 144 64"; do
  set -- $c; name=$1; N=$8
  $PY gen_tabu.py $OUT/$name ${@:2:6}
  for M in $((N/4)) $((N/2)) $N $((2*N)); do
    ./tabu_mimo cpuref $OUT/$name.bin $OUT/${name}_cpu_M$M.bin $M
    $PY eval_tabu.py $OUT/$name $OUT/${name}_cpu_M$M.bin "[$name] tabu M=$M"
    ./tabu_mimo cpu6 $OUT/$name.bin $M 6
  done
  ./tabu_mimo verify $OUT/$name.bin $OUT/${name}_gpu.bin $N
  $PY eval_tabu.py $OUT/$name $OUT/${name}_gpu.bin "[$name] GPU tabu M=$N"
  ./tabu_mimo throughput $OUT/$name.bin $OUT/${name}_throughput.csv; cat $OUT/${name}_throughput.csv
  ./tabu_mimo latency $OUT/$name.bin $OUT/${name}_latency.csv; cat $OUT/${name}_latency.csv
  rm -f $OUT/$name.bin $OUT/*_M*.bin
done
tar czf mimo_tabu_results.tgz $OUT; echo "== MIMO-TABU-DONE"
