#!/bin/bash
# Sequential revision runs. Refuses a step when clocks are not locked; logs clocks, temperature, load.
export SB_REPO=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}
D=$SB_REPO/sweep_out/revision; export PYTHONPATH=$D/pydeps; cd $D
PY=${PY:-python3}; G=/sys/class/devfreq/17000000.gpu
state(){ echo "[$(date '+%F %T')] $1 gpu_min=$(cat $G/min_freq) gpu_cur=$(cat $G/cur_freq) cpu_min=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) temps=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' ') load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a results/status.log; }
step(){ n=$1; shift; state "$n START"
 [ "$(cat $G/min_freq)" = 1020000000 ] && [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq)" = 1728000 ] || { state "$n SKIPPED clocks not locked"; return 1; }
 $PY -u "$@" > results/$n.log 2>&1; rc=$?; state "$n END rc=$rc"; return $rc; }
step tts_eta jetson_tts_eta.py $D/results/tts_eta.csv
step tail jetson_tail_latency.py $D/results/tail.csv 1000
step baselines jetson_baselines.py $D/results/baselines.csv
state ALL-FINISHED
