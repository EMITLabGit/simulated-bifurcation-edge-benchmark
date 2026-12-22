#!/bin/bash
# Fastest-edge-software benchmark. bash run_edge.sh [sections]   (results -> $OUT, packed to edge_results.tgz)
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$SB_REPO/sweep_out/edge/results}; mkdir -p "$OUT"; LOG=$OUT/run.log
{ echo "== $(date -Is) host=$(hostname)"; head -1 /etc/nv_tegra_release 2>/dev/null; nvpmodel -q 2>/dev/null | head -2
  for f in /sys/class/devfreq/17000000.gpu/{min_freq,cur_freq,max_freq} /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq; do [ -r $f ] && echo "$f $(cat $f)"; done
  $PY -c "import torch,numba;print('torch',torch.__version__,'numba',numba.__version__,'cuda',torch.cuda.is_available())"
  bash "$KIT/build.sh"; } 2>&1 | tee -a "$LOG"
$PY "$KIT/bench_edge.py" "$OUT" ${1:-} 2>&1 | tee -a "$LOG"
cd "$OUT" && tar czf ../edge_results.tgz . && echo "packed $(dirname $OUT)/edge_results.tgz" | tee -a "$LOG"
