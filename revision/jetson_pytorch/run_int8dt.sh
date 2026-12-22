#!/bin/bash
# INT8 dt fix (2026-12-16): time the shipped-rounding fix (int8_rn, dt = 25/64) against int8_dt
# (12-bit dt and dt*alpha constants, dt = 1638/4096), same harness and clock checks as run_all.sh.
# About 20-30 min, mostly loading the 4500-node graphs.  Run with clocks locked (sudo jetson_clocks).
D=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/revision
source <(sed '/^step tts_eta/,$d' $D/run_all.sh)
cp "$(dirname "$0")"/{int8_rn.py,_common.py} $D/ 2>/dev/null
SB_DTYPES=int8_rn,int8_dt step tts_int8dt jetson_tts_eta.py $D/results/tts_int8dt.csv
cd $D/results && tar czf int8dt_results.tgz tts_int8dt.csv tts_int8dt.log status.log && sha256sum int8dt_results.tgz
state INT8DT-FINISHED
