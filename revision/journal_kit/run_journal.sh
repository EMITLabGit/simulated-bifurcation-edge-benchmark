#!/bin/bash
# Journal-revision Jetson runs (about 1 h). Run from anywhere; results go to $OUT.
#   bash run_journal.sh            full run
#   SMOKE=1 bash run_journal.sh    2-minute check at 1000 nodes
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$SB_REPO/sweep_out/journal/results}; mkdir -p "$OUT"
LOG=$OUT/run.log
{
echo "== $(date -Is) host=$(hostname)"
cat /etc/nv_tegra_release 2>/dev/null | head -1
nvpmodel -q 2>/dev/null | head -2
for f in /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/{min_freq,cur_freq,max_freq} \
         /sys/class/devfreq/17000000.gpu/{min_freq,cur_freq,max_freq}; do [ -r $f ] && echo "$f $(cat $f)"; done
$PY -c "import torch,numba;print('torch',torch.__version__,'numba',numba.__version__,'cuda',torch.cuda.is_available())"
} 2>&1 | tee -a "$LOG"
if [ "${SMOKE:-0}" = 1 ]; then
  SB_SIZES=1000 SB_SEEDS=2 SB_TAIL=50 $PY "$KIT/jetson_graph_tts.py" "$OUT/smoke" 2>&1 | tee -a "$LOG"
  SB_SIZES=1000 SB_SEEDS=2 $PY "$KIT/jetson_cpu_parallel.py" "$OUT/smoke" 2>&1 | tee -a "$LOG"
  echo SMOKE-FINISHED | tee -a "$LOG"; exit 0
fi
$PY "$KIT/jetson_graph_tts.py" "$OUT" 2>&1 | tee -a "$LOG"
$PY "$KIT/jetson_cpu_parallel.py" "$OUT" 2>&1 | tee -a "$LOG"
cd "$OUT" && tar czf ../journal_results.tgz --exclude=smoke . && echo "packed $(dirname $OUT)/journal_results.tgz" | tee -a "$LOG"
echo JOURNAL-FINISHED | tee -a "$LOG"
