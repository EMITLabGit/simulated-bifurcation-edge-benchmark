#!/bin/bash
# Run 8: K2000 on the Jetson (SA, tabu, GPU tabu, GPU SB), TTS99 to cut >= 33,000 and energy to solution.
#   K2000=/path/to/K2000.txt bash run_k2000.sh      full run (about 30 to 60 minutes; see README.md)
#   SMOKE=1 bash run_k2000.sh                         2-minute dry run (no quiet gate, results go to run8_k2000_smoke)
#   SECTIONS="sb gtabu" bash run_k2000.sh             only some sections (check always runs first)
set -u; cd "$(dirname "$0")"
PY=${PY:-$HOME/pytorch_venv/bin/python}; [ -x "$PY" ] || PY=python3
export K2000=${K2000:-$PWD/K2000.txt}
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
R=$SB_REPO/sweep_out/edge
if [ -n "${SMOKE:-}" ]; then OUT=$R/run8_k2000_smoke; else OUT=$R/run8_k2000; fi
mkdir -p $OUT; LOG=$OUT/run.log; ST=$OUT/status.txt
G=/sys/class/devfreq/17000000.gpu
st() { echo "$(date -Is) $*" | tee -a $ST; }
[ -f "$K2000" ] || { st "ABORTED no instance file at $K2000 (set K2000=/path/to/file)"; exit 1; }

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

st "start $( [ -n "${SMOKE:-}" ] && echo SMOKE ) instance $K2000"
{ echo "== $(date -Is) host=$(hostname)"; head -1 /etc/nv_tegra_release 2>/dev/null; nvpmodel -q 2>/dev/null | head -2
  cat $G/{min_freq,cur_freq,max_freq} 2>/dev/null; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sort | uniq -c
  sha256sum "$K2000" sa6_c.c tabu_c.c tabu_gpu.cu sb_fast.py bench_k2000.py k2000.py
  bash build.sh
  sleep 5; python3 power.py --warm 1 -- sleep 8; } 2>&1 | tee -a $LOG

run() { st "section $1"; $PY bench_k2000.py $OUT $1 2>&1 | grep -v "NumPy version\|warnings.warn" | tee -a $LOG; return ${PIPESTATUS[0]}; }

run check; rc=$?
if [ $rc -ne 0 ]; then st "ABORTED self-check failed, see $OUT/check.csv (the instance line says whether the file is a valid K2000)"; exit 3; fi
grep -q "^GPU_tabu.*SKIP" $OUT/check.csv && { st "GPU tabu check skipped: gtabu section skipped"; NOGT=1; }
grep -q "^SB.*SKIP" $OUT/check.csv && { st "SB check skipped: sb section skipped"; NOSB=1; }
for sec in ${SECTIONS:-idle sa_sched sa1 sa6 tabu1 gtabu sb}; do
  case $sec in gtabu) [ -n "${NOGT:-}" ] && continue ;; sb) [ -n "${NOSB:-}" ] && continue ;; esac
  run $sec
done
python3 power.py --warm 1 -- sleep 8 2>&1 | tee -a $LOG
cp bench_k2000.py ana_k2000.py k2000.py run_k2000.sh $OUT/
python3 ana_k2000.py $OUT > $OUT/summary.txt 2>&1; st "analysis rc=$?"
cd $R && tar czf $(basename $OUT)_results.tgz -C $OUT . && sha256sum $(basename $OUT)_results.tgz | tee -a $LOG | tee -a $ST
st "K2000-RUN-FINISHED"
