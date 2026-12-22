#!/bin/bash
# Quiet-board control for the GPU numbers (about 10-15 minutes). Same text-console steps as run 6:
#   sudo systemctl isolate multi-user.target ; sudo jetson_clocks ; then: nohup setsid bash run_quiet.sh > console.log 2>&1 &
set -u; cd "$(dirname "$0")"
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
R=$SB_REPO/sweep_out/edge; OUT=$R/run6_quiet; mkdir -p $OUT; LOG=$OUT/run.log; ST=$OUT/status.txt
G=/sys/class/devfreq/17000000.gpu
st() { echo "$(date -Is) $*" | tee -a $ST; }
if [ "$(cat $G/min_freq)" != "$(cat $G/max_freq)" ]; then st "ABORTED gpu clocks not locked; run: sudo jetson_clocks"; exit 1; fi
if pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null; then st "ABORTED desktop is running; run: sudo systemctl isolate multi-user.target, then sudo jetson_clocks"; [ -z "${FORCE:-}" ] && exit 1; fi
st start
{ echo "== $(date -Is)"; cat $G/{min_freq,cur_freq,max_freq}; bash build.sh; sleep 5; python3 power.py --warm 1 -- sleep 8; } 2>&1 | tee -a $LOG
for sec in idle gputabu fused fbatch; do st "section $sec"; $PY bench_quiet.py $OUT $sec 2>&1 | grep -v "NumPy version\|warnings.warn" | tee -a $LOG; done
cp bench_quiet.py ana_quiet.py run_quiet.sh $OUT/
python3 ana_quiet.py $OUT $R/run3 $R/run5c/data > $OUT/summary.txt 2>&1; st "analysis rc=$?"
cd $R && tar czf run6_quiet_results.tgz -C $OUT . && sha256sum run6_quiet_results.tgz | tee -a $ST
st QUIET-RUN-FINISHED
