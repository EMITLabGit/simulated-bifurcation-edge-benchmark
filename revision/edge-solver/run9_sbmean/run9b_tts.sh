#!/bin/bash
# Run 9b: repeats only the high-quality timing of run 9 (about 14 minutes), because the over-current counter moved in the first one.
# Up to 3 attempts, stops at the first one with no over-current event. Results: sweep_out/edge/run9b_tts/try1.. ; run 9 is not touched.
set -u; cd ~/edge_kit/run9_sbmean || exit 1
PY=$HOME/pytorch_venv/bin/python; export SB_REPO=$HOME/simulated-bifurcation-edge-benchmark; OUT=$SB_REPO/sweep_out/edge/run9b_tts${SMOKE:+_smoke}; mkdir -p "$OUT"
oc() { $PY -c 'from common import oc3; print(oc3())'; }
G=/sys/class/devfreq/17000000.gpu
if [ -z "${SMOKE:-}" ]; then
  [ "$(cat $G/min_freq)" = "$(cat $G/max_freq)" ] || { echo "ABORTED clocks not locked"; exit 1; }
  pgrep -x Xorg >/dev/null && { echo "ABORTED desktop is running"; exit 1; }
fi
for t in ${SMOKE:+1} $([ -z "${SMOKE:-}" ] && echo 1 2 3); do
  D=$OUT/try$t; mkdir -p "$D"
  $PY - "$D/oc_log.csv" <<'P' &
import sys, time
from common import oc3
w = open(sys.argv[1], "w", buffering=1); last = None
while True:
    c = oc3()
    if c != last: w.write(f"{time.strftime('%H:%M:%S')},{c}\n"); last = c
    time.sleep(1)
P
  S=$!; a=$(oc); $PY bench9.py "$D" tts > "$D/run.log" 2>&1; rc=$?; b=$(oc); kill $S
  echo "$(date '+%F %T') try $t rc=$rc over-current $a -> $b" | tee -a "$OUT/status.txt"
  [ $rc -eq 0 ] || exit $rc
  [ "$a" = "$b" ] && break
done
echo "RUN9B-FINISHED" | tee -a "$OUT/status.txt"
