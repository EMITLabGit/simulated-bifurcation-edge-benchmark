#!/bin/bash
# Run 7: SA on the 60-node CIM task, with tabu in the same session and harness. About 10 minutes.
#   bash run_n60.sh            full run (needs the quiet board: desktop stopped, sudo jetson_clocks)
#   SMOKE=1 bash run_n60.sh    1-minute dry run (no quiet gate, results go to run7_n60_smoke)
set -u; cd "$(dirname "$0")"
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
R=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/edge
if [ -n "${SMOKE:-}" ]; then OUT=$R/run7_n60_smoke; else OUT=$R/run7_n60; fi
mkdir -p $OUT; LOG=$OUT/run.log; ST=$OUT/status.txt
G=/sys/class/devfreq/17000000.gpu
st() { echo "$(date -Is) $*" | tee -a $ST; }
if [ -z "${SMOKE:-}" ]; then
  if [ "$(cat $G/min_freq)" != "$(cat $G/max_freq)" ]; then st "ABORTED gpu clocks not locked (min $(cat $G/min_freq) max $(cat $G/max_freq)); run: sudo jetson_clocks"; exit 1; fi
  if pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null; then
    st "ABORTED desktop is running. Run: sudo systemctl isolate multi-user.target, then sudo jetson_clocks, then start again"; [ -z "${FORCE:-}" ] && exit 1; fi
fi
st "start $( [ -n "${SMOKE:-}" ] && echo SMOKE )"
{ echo "== $(date -Is) host=$(hostname)"; nvpmodel -q 2>/dev/null | head -2; cat $G/{min_freq,cur_freq,max_freq}
  sha256sum n60c.c sa6_c.c tabu_c.c sa_gpu.cu bench_n60.py refsa.py csa.py gsa.py g60_ref.json
  bash build.sh
  NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
  $NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libsa_gpu.so sa_gpu.cu && echo GPU-BUILD-OK; } 2>&1 | tee -a $LOG
run() { st "section $1"; $PY bench_n60.py $OUT $1 2>&1 | grep -v "NumPy version\|warnings.warn" | tee -a $LOG; return ${PIPESTATUS[0]}; }
run check; rc=$?
if [ $rc -ne 0 ]; then
  if grep "FAIL" $OUT/check.csv | grep -qv "^GPU_vs_C"; then st "ABORTED CPU self-check failed, see $OUT/check.csv"; exit 3; fi
  st "GPU self-check failed: gsa skipped"; NOGPU=1
fi
grep -q "^GPU_vs_C" $OUT/check.csv || NOGPU=1
for sec in idle tabu1 sa1 tabu6 sa6 gsa; do
  [ "$sec" = gsa ] && [ -n "${NOGPU:-}" ] && { st "skip gsa (no GPU check)"; continue; }
  run $sec
done
cp bench_n60.py ana_n60.py run_n60.sh n60c.c $OUT/
$PY ana_n60.py $OUT $R/run5c/data > $OUT/summary.txt 2>&1; st "analysis rc=$?"; cat $OUT/summary.txt | tee -a $LOG
cd $R && tar czf $(basename $OUT)_results.tgz -C $OUT . && sha256sum $(basename $OUT)_results.tgz | tee -a $LOG | tee -a $ST
st "N60-RUN-FINISHED"
