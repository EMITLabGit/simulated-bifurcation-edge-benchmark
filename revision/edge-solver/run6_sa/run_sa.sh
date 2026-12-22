#!/bin/bash
# Run 6: simulated annealing (SA) on the Jetson. Each section in its own process, like run 5 / the tenure rerun.
#   bash run_sa.sh            full run (about 1.5 to 2.5 hours; see README.md)
#   SMOKE=1 bash run_sa.sh    2-minute dry run on tiny shapes (no quiet gate, results go to run6_sa_smoke)
#   SECTIONS="sa1 sa6" bash run_sa.sh   only some sections (check always runs first)
# Before a real run: stop the desktop and lock the clocks (README.md, "Before you start").
set -u; cd "$(dirname "$0")"
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
R=$SB_REPO/sweep_out/edge
if [ -n "${SMOKE:-}" ]; then OUT=$R/run6_sa_smoke; else OUT=$R/run6_sa; fi
mkdir -p $OUT; LOG=$OUT/run.log; ST=$OUT/status.txt
G=/sys/class/devfreq/17000000.gpu
st() { echo "$(date -Is) $*" | tee -a $ST; }

# ---------------------------------------------------------------- quiet gate (skipped for SMOKE)
gpu_load_file() { for f in /sys/devices/platform/bus@0/17000000.gpu/load /sys/devices/platform/17000000.gpu/load /sys/devices/gpu.0/load; do [ -r $f ] && { echo $f; return; }; done; }
if [ -z "${SMOKE:-}" ]; then
  if [ "$(cat $G/min_freq)" != "$(cat $G/max_freq)" ]; then st "ABORTED gpu clocks not locked (min $(cat $G/min_freq) max $(cat $G/max_freq)); run: sudo jetson_clocks"; exit 1; fi
  if pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null; then
    st "ABORTED desktop is running (Xorg/gnome-shell keep the GPU busy). Run: sudo systemctl isolate multi-user.target, then sudo jetson_clocks, then start again"; [ -z "${FORCE:-}" ] && exit 1; fi
  LF=$(gpu_load_file); maxl=0
  read -r _ a1 b1 c1 d1 e1 f1 g1 _ < /proc/stat
  for i in $(seq 25); do l=$( [ -n "$LF" ] && cat $LF || echo 0 ); [ "$l" -gt "$maxl" ] && maxl=$l; sleep 0.2; done
  read -r _ a2 b2 c2 d2 e2 f2 g2 _ < /proc/stat
  busy=$(( (a2+b2+c2+f2+g2) - (a1+b1+c1+f1+g1) )); tot=$(( busy + (d2+e2) - (d1+e1) )); cpu=$(( 100 * busy / (tot > 0 ? tot : 1) ))
  st "quiet gate: gpu load max ${maxl}/1000 over 5 s (file ${LF:-none}), cpu busy ${cpu}%"
  if [ "$maxl" -gt 20 ] || [ "$cpu" -gt 10 ]; then st "ABORTED quiet gate failed (need gpu load <= 20/1000 and cpu <= 10%). Close other programs; FORCE=1 overrides"; [ -z "${FORCE:-}" ] && exit 1; fi
fi

st "start $( [ -n "${SMOKE:-}" ] && echo SMOKE )"
{ echo "== $(date -Is) host=$(hostname)"; head -1 /etc/nv_tegra_release; nvpmodel -q 2>/dev/null | head -2
  cat $G/{min_freq,cur_freq,max_freq}; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sort | uniq -c
  sha256sum sa6_c.c sa_gpu.cu bench_sa.py refsa.py csa.py gsa.py tabu_c.c
  bash build.sh
  NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
  $NVCC -O3 -arch=sm_87 -shared -Xcompiler -fPIC -o libsa_gpu.so sa_gpu.cu && echo GPU-BUILD-OK
  sleep 5; python3 power.py --warm 1 -- sleep 8; } 2>&1 | tee -a $LOG

run() { st "section $1"; $PY bench_sa.py $OUT $1 2>&1 | grep -v "NumPy version\|warnings.warn" | tee -a $LOG; return ${PIPESTATUS[0]}; }

# ---------------------------------------------------------------- self-check first: a wrong solver must not be timed
run check; rc=$?
if [ $rc -ne 0 ]; then
  if grep -q "FAIL" $OUT/check.csv && grep "FAIL" $OUT/check.csv | grep -qv "^GPU_vs_C"; then st "ABORTED CPU self-check failed, see $OUT/check.csv"; exit 3; fi
  st "GPU self-check failed: GPU sections skipped"; NOGPU=1
fi
grep -q "^GPU_vs_C" $OUT/check.csv || NOGPU=1
SEC_DEFAULT="idle tabu1 sa1 sa1e sa6 gsa tts_sa tts_gsa ctl"
for sec in ${SECTIONS:-$SEC_DEFAULT}; do
  case $sec in gsa|tts_gsa) [ -n "${NOGPU:-}" ] && { st "skip $sec (no GPU check)"; continue; } ;; esac
  run $sec
done
python3 power.py --warm 1 -- sleep 8 2>&1 | tee -a $LOG
cp bench_sa.py ana_sa.py run_sa.sh sa6_c.c sa_gpu.cu refsa.py $OUT/
$PY ana_sa.py $OUT $R/run3 $R/run5 $R/run5_tenure_n20 > $OUT/summary.txt 2>&1; st "analysis rc=$?"
cd $R && tar czf $(basename $OUT)_results.tgz -C $OUT . && sha256sum $(basename $OUT)_results.tgz | tee -a $LOG | tee -a $ST
st "SA-RUN-FINISHED"
