#!/bin/bash
# Reruns after the 2026-12-14 code verification (about 25-40 min). Same clock checks and logging as run_all.sh.
#  1. baselines: row-access SA/tabu, every tabu checkpoint timed as its own run, one pinned core.
#  2. tail at 100-1500 nodes, quiet-gated and with the Ising model built once (as tail_fast.py did from 2000 up).
# Best run with the desktop session stopped:  sudo systemctl isolate multi-user.target  (and sudo jetson_clocks)
D=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/revision
source <(sed '/^step tts_eta/,$d' $D/run_all.sh)
PY="taskset -c 2 $PY" step baselines_v2 jetson_baselines.py $D/results/baselines_v2.csv
SB_SIZES=100,500,1000,1500 step tail_small_gated jetson_tail_fast.py $D/results/tail_small_gated.csv 1000
# 3. direct CPU (FP32) time to eta, replacing the setup + K*t_iter model in Table III and the CPU/GPU crossover
SB_DTYPES=fp32 step tts_cpu_fp32 jetson_tts_eta.py $D/results/tts_cpu_fp32.csv --device cpu
state FIX-FINISHED
