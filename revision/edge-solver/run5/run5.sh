#!/bin/bash
# Run 5: follow-up experiments. bash run5.sh   (about 30-60 min; keep the desktop idle)
set -u
KIT=$(cd "$(dirname "$0")" && pwd); cd "$KIT"
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$SB_REPO/sweep_out/edge/run5}; mkdir -p "$OUT"; LOG=$OUT/run.log
{ echo "== $(date -Is) host=$(hostname)"; head -1 /etc/nv_tegra_release; nvpmodel -q 2>/dev/null | head -2
  for f in /sys/class/devfreq/17000000.gpu/{min_freq,cur_freq,max_freq} /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq; do [ -r $f ] && echo "$f $(cat $f)"; done
  python3 power.py; bash build.sh; } 2>&1 | tee -a "$LOG"
$PY bench5.py "$OUT" ${SECTIONS:-idle,fused,fbatch,p99,i8mm,n60,idle} 2>&1 | tee -a "$LOG"
cd "$OUT/.." && tar czf run5_results.tgz -C "$OUT" . && sha256sum run5_results.tgz | tee -a "$LOG"
echo RUN5-COMPLETE | tee -a "$LOG"
