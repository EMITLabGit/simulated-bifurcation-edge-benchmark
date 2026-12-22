#!/bin/bash
D=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/revision
source <(sed '/^step tts_eta/,$d' $D/run_all.sh)
sleep 45
SB_SIZES=2000,2500,3000,3500,4000,4500 step tail_fast jetson_tail_fast.py $D/results/tail_fast.csv 1000
step baselines jetson_baselines.py $D/results/baselines.csv
for t in int8 int8_rn fp64; do SB_SIZES=4500 SB_DTYPES=$t step supp_4500_$t jetson_tts_eta.py $D/results/supp_4500_$t.csv; done
SB_SIZES=100,500,1000 step repeat_small jetson_tts_eta.py $D/results/repeat_small.csv
state REST-FINISHED
