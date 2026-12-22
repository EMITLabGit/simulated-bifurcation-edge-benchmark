#!/usr/bin/env bash
# K-best timing on the Jetson for one 5G NR slot (273 PRB x 144 problems = 39,312), same channels as the tabu MIMO kit.
#   CHECK=1 bash run_kbest.sh   checks only (C double == Python, CPU float == C double, GPU == CPU float, BER), ~5 min, any board state
#   bash run_kbest.sh           checks + timing (1 core, 6 cores, GPU); run on a quiet board: desktop stopped, sudo jetson_clocks
# Output: results/ and kbest_results.tgz; last line KBEST-DONE
set -uo pipefail
cd "$(dirname "$0")"; OUT=results; mkdir -p $OUT; exec > >(tee -a $OUT/run.log) 2>&1
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}; PY=${PY:-python3}
echo "== $(date) host=$(hostname) CHECK=${CHECK:-0}"
if [ -z "${CHECK:-}" ] && [ -z "${FORCE:-}" ]; then
  G=$(ls -d /sys/devices/platform/bus@0/17000000.gpu/devfreq/* 2>/dev/null | head -1)
  if [ -n "$G" ] && [ "$(cat $G/min_freq)" != "$(cat $G/max_freq)" ]; then echo "ABORT: GPU clocks not locked (run sudo jetson_clocks; FORCE=1 overrides)"; exit 2; fi
  if pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null; then echo "ABORT: desktop running (sudo systemctl isolate multi-user.target, then sudo jetson_clocks; FORCE=1 overrides)"; exit 2; fi
fi
$NVCC -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o kbest kbest.cu || exit 1
echo "-- C double vs Python reference (small batches)"; $PY tests/t_c_vs_python.py ./kbest | tee $OUT/check_python.txt
CSV=$OUT/gpu_throughput.csv; [ -f $CSV ] || echo "mode,n,nA,K,threads,B,batch_ms,problems_per_s" > $CSV
for c in "q16 qpsk 16 10" "q32 qpsk 32 10" "qam16 16qam 16 24"; do
  set -- $c; name=$1
  $PY gen_kbest.py $OUT/$name $2 $3 $3 $4 273 144
  for K in 8 16 64; do
    ./kbest ref $OUT/$name.bin $OUT/${name}_ref_K$K.bin $K
    $PY eval_kbest.py $OUT/$name $OUT/${name}_ref_K$K.bin "[$name] K=$K C double"
    ./kbest cpu $OUT/$name.bin $OUT/${name}_f_K$K.bin $K 6
    $PY eval_kbest.py $OUT/$name $OUT/${name}_f_K$K.bin "[$name] K=$K CPU float 6 threads" $OUT/${name}_ref_K$K.bin
    ./kbest verify $OUT/$name.bin $OUT/${name}_g_K$K.bin $K
    $PY eval_kbest.py $OUT/$name $OUT/${name}_g_K$K.bin "[$name] K=$K GPU" $OUT/${name}_f_K$K.bin
    if [ -z "${CHECK:-}" ]; then
      ./kbest cpu $OUT/$name.bin /dev/null $K 1
      ./kbest cpu $OUT/$name.bin /dev/null $K 6
      ./kbest throughput $OUT/$name.bin $K $CSV
    fi
  done
  rm -f $OUT/$name.bin $OUT/*_K*.bin
done
[ -z "${CHECK:-}" ] && cat $CSV
tar czf kbest_results.tgz $OUT; echo "== KBEST-DONE"
