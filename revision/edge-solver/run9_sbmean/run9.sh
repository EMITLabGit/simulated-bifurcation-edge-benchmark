#!/bin/bash
# Run 9: SB with the mean edge weight removed, paper SB as control in the same session (about 25 minutes).
#   bash run9.sh          full run (needs the quiet board: desktop stopped, sudo jetson_clocks)
#   SMOKE=1 bash run9.sh  short dry run, no quiet gate, results go to run9_sbmean_smoke
set -u; cd "$(dirname "$0")"
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
R=$SB_REPO/sweep_out/edge; OUT=$R/run9_sbmean${SMOKE:+_smoke}; mkdir -p $OUT; LOG=$OUT/run.log; ST=$OUT/status.txt
G=/sys/class/devfreq/17000000.gpu
st() { echo "$(date -Is) $*" | tee -a $ST; }
if [ -z "${SMOKE:-}" ]; then
  if [ "$(cat $G/min_freq)" != "$(cat $G/max_freq)" ]; then st "ABORTED gpu clocks not locked; run: sudo jetson_clocks"; exit 1; fi
  if pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null; then st "ABORTED desktop is running"; [ -z "${FORCE:-}" ] && exit 1; fi
fi
st "start ${SMOKE:+SMOKE}"
{ hostname; nvpmodel -q 2>/dev/null | head -2; cat $G/{min_freq,cur_freq,max_freq}; sha256sum *.py *.cu; bash build.sh; } 2>&1 | tee -a $LOG
for sec in check ${SECTIONS:-idle fused fbatch tts pt cpu n60}; do
  st "section $sec"; $PY bench9.py $OUT $sec 2>&1 | grep -v "NumPy version\|warnings.warn" | tee -a $LOG; rc=${PIPESTATUS[0]}
  [ $rc -ne 0 ] && { st "section $sec rc=$rc"; [ $sec = check ] && { st "ABORTED self-check failed"; exit 3; }; }
done
[ -z "${SMOKE:-}" ] && $PY ana9.py $R > $OUT/summary.txt 2>&1; st "analysis done"
cp *.py *.cu run9.sh $OUT/; cd $R && tar czf $(basename $OUT)_results.tgz -C $OUT . && sha256sum $(basename $OUT)_results.tgz | tee -a $ST
st "RUN9-FINISHED"
