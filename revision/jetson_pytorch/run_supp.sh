#!/bin/bash
# Waits for run_all.sh, then fills the cells lost to the FP64 N=4500 allocation failure.
# N=100 repeat is stored separately as a check; it does not replace the original rows.
D=${SB_REPO:-$HOME/simulated-bifurcation-edge-benchmark}/sweep_out/revision
while pgrep -f "$D/run_all.sh" >/dev/null; do sleep 10; done
source <(sed '/^step tts_eta/,$d' $D/run_all.sh)
export SB_SIZES=4500
for t in int8 int8_rn fp64; do SB_DTYPES=$t step supp_4500_$t jetson_tts_eta.py $D/results/supp_4500_$t.csv; done
export SB_SIZES=100; step repeat_100 jetson_tts_eta.py $D/results/repeat_100.csv
state SUPP-FINISHED
