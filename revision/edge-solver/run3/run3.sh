#!/bin/bash
# Run 3: paper-grade head-to-head + energy. bash run3.sh   (about 40-70 min; desktop idle)
set -u
KIT=$(cd "$(dirname "$0")" && pwd); cd "$KIT"
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$SB_REPO/sweep_out/edge/run3}; mkdir -p "$OUT"; LOG=$OUT/run.log
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
{ echo "== $(date -Is) host=$(hostname)"; head -1 /etc/nv_tegra_release; nvpmodel -q 2>/dev/null | head -2
  for f in /sys/class/devfreq/17000000.gpu/{min_freq,cur_freq,max_freq} /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq; do [ -r $f ] && echo "$f $(cat $f)"; done
  python3 power.py
  bash build.sh
  $NVCC -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o tabu_mimo tabu_mimo.cu && echo TABU_MIMO-OK
  $NVCC -O3 -arch=sm_87 -o sb_mimo sb_mimo.cu && echo SB_MIMO-OK; } 2>&1 | tee -a "$LOG"
$PY bench_full.py "$OUT" ${SECTIONS:-idle,sb,tabu1,tabu6,gputabu,sbbatch} 2>&1 | tee -a "$LOG"
# ---- MIMO energy: one 100 MHz slot per launch, sustained 4 s under the power sampler
M=$OUT/mimo; mkdir -p $M
for c in "q16 qpsk 16 16 10 32" "q32 qpsk 32 32 10 64"; do
  set -- $c; name=$1; N=$6
  python3 gen_problems.py $M/${name}_sb $2 $3 $4 $5 273 144 50 1.0 0 2>&1 | grep -v Warn | tee -a "$LOG"
  python3 gen_tabu.py $M/${name}_tb $2 $3 $4 $5 273 144 2>&1 | grep -v Warn | tee -a "$LOG"
  for K in 25 50; do for ci in 0 1 2 3 4; do python3 power.py --warm 0.5 -- ./sb_mimo sustain $M/${name}_sb.bin $ci $K 4; done; done 2>&1 | grep -E "SUSTAIN|POWER|error" | tee -a "$LOG"
  for Mv in $((N/4)) $((N/2)) $N $((2*N)); do for th in 128 256; do python3 power.py --warm 0.5 -- ./tabu_mimo sustain $M/${name}_tb.bin $Mv $th 4; done
    python3 power.py -- ./tabu_mimo cpu6 $M/${name}_tb.bin $Mv 6; done 2>&1 | grep -E "SUSTAIN|POWER|cpu6|error" | tee -a "$LOG"
  rm -f $M/*.bin
done
python3 power.py --warm 1 -- sleep 6 2>&1 | tee -a "$LOG"
cd "$OUT/.." && tar czf run3_results.tgz -C "$OUT" . && sha256sum run3_results.tgz | tee -a "$LOG"
echo RUN3-COMPLETE | tee -a "$LOG"
