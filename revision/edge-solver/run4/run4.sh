#!/bin/bash
# Run 4 (overnight follow-ups). Lives in ~/edge_kit/run4 next to copies of the run3 files. bash run4.sh
set -u
KIT=$(cd "$(dirname "$0")" && pwd); cd "$KIT"
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$SB_REPO/sweep_out/edge/run4}; mkdir -p "$OUT"; LOG=$OUT/run.log
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
{ echo "== $(date -Is)"; nvpmodel -q 2>/dev/null | head -2; cat /sys/class/devfreq/17000000.gpu/cur_freq 2>/dev/null
  [ -f libtabu.so ] && [ -f libtabu_gpu.so ] || bash build.sh
  $NVCC -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o tabu_mimo tabu_mimo.cu && echo TABU_MIMO-OK; } 2>&1 | tee -a "$LOG"
# GPU sections in their own processes so the torch context never shares memory with GPU tabu
for sec in hiq_gpu hiq_cpu hiq_sb agents tabu6; do $PY bench4.py "$OUT" $sec 2>&1 | tee -a "$LOG"; done
# MIMO 6-core CPU energy with long windows (REPS repeats of one slot)
M=$OUT/mimo; mkdir -p $M
for c in "q16 16 32" "q32 32 64"; do set -- $c; name=$1; Nt=$2; N=$3
  python3 gen_tabu.py $M/${name}_tb qpsk $Nt $Nt 10 273 144 2>&1 | grep -v Warn | tee -a "$LOG"
  for Mv in $((N/4)) $((N/2)) $N $((2*N)); do
    r=$(( 4000 / (Mv * (N/16)) + 3 )); REPS=$r python3 power.py --warm 0.5 -- ./tabu_mimo cpu6 $M/${name}_tb.bin $Mv 6
  done 2>&1 | grep -E "POWER|cpu6|error" | tee -a "$LOG"
  rm -f $M/*.bin
done
python3 power.py --warm 1 -- sleep 6 2>&1 | tee -a "$LOG"
cd "$OUT/.." && tar czf run4_results.tgz -C "$OUT" . && sha256sum run4_results.tgz | tee -a "$LOG"
echo RUN4-COMPLETE | tee -a "$LOG"
