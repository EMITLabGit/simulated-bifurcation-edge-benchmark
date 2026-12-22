#!/bin/bash
D=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/revision
source <(sed '/^step tts_eta/,$d' $D/run_all.sh)
sleep 20
step baselines jetson_baselines.py $D/results/baselines.csv
SB_SIZES=4500 SB_DTYPES=fp64 step supp_4500_fp64 jetson_tts_eta.py $D/results/supp_4500_fp64.csv
state LAST-FINISHED
