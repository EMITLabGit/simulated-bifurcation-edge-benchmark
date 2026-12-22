#!/usr/bin/env bash
# MIMO-SB feasibility run on the Jetson Orin Nano.  Expected wall time: about 10-20 min (no long runs).
# Prereq (once per boot, needs sudo):  sudo jetson_clocks      Close desktop GPU apps while it runs.
# Usage:  bash run_jetson.sh            -> results in ./mimo_results_<host>_<date>.tar.gz
set -euo pipefail
cd "$(dirname "$0")"
OUT=results; mkdir -p $OUT; LOG=$OUT/run.log; exec > >(tee -a $LOG) 2>&1
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
echo "== $(date) host=$(hostname)"; cat /etc/nv_tegra_release 2>/dev/null || true
nvpmodel -q 2>/dev/null | head -2 || true
python3 -c "import numpy, numba" 2>/dev/null || { echo "need: pip3 install numba  (numpy already present)"; exit 1; }

echo "== build"; $NVCC -O3 -arch=sm_87 -o sb_mimo sb_mimo.cu
echo "== mapping self-test (CPU, ~10 s)"; python3 test_mapping.py

# name  mod Nt Nr SNR  groups G K  dt  reg      (273 groups x 144 = one 100 MHz / 30 kHz slot = 39,312 problems)
CASES=(
 "q16 qpsk 16 16 10 273 144 50 1.0 0"
 "q32 qpsk 32 32 10 273 144 50 1.0 0"
 "m16 16qam 16 16 20 273 144 100 1.0 20"
)
for c in "${CASES[@]}"; do
  set -- $c; name=$1
  echo "== [$name] generate"; python3 gen_problems.py $OUT/$name ${@:2}
  echo "== [$name] verify GPU vs CPU reference";  ./sb_mimo verify $OUT/$name.bin $OUT/${name}_gpu.bin | tee $OUT/${name}_verify.txt
  python3 eval_kernel.py $OUT/$name $OUT/${name}_gpu.bin "[$name] GPU" | tee -a $OUT/${name}_verify.txt
  echo "== [$name] single-problem latency"; ./sb_mimo latency $OUT/$name.bin $OUT/${name}_latency.csv; cat $OUT/${name}_latency.csv
  echo "== [$name] full-slot throughput";   ./sb_mimo throughput $OUT/$name.bin $OUT/${name}_throughput.csv; cat $OUT/${name}_throughput.csv
  rm -f $OUT/$name.bin   # large; regenerated deterministically by gen_problems.py
done
echo "== optional: PyTorch eager vs CUDA graph (per-op kernels)"
timeout 600 python3 torch_graph_sb.py $OUT/torch_graph.csv || echo "torch graph step failed/skipped"
python3 summarize.py $OUT | tee $OUT/summary.txt || true
T=mimo_results_$(hostname)_$(date +%Y%m%d_%H%M).tar.gz; tar czf $T $OUT; echo "== DONE -> $T"
