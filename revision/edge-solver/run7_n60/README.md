# Run 7: SA on the 60-node CIM task (fills the last SA TODO of Table targets)

Same task as run 5 (bench5.py section n60): 100 graphs of 60 nodes, 50% density, success = cut >= 0.93 x ground state
(g60_ref.json). SA uses the paper schedule (T0 = 0.25 sqrt(N), T1 = 0.1 T0, sequential sweeps), the C and GPU code of run 6.
Tabu runs in the same session and harness, so SA and tabu are compared like for like; tabu1 repeats run 5's inputs exactly
(success rates must be identical to run 5, times close).

Sections: check (C batch == run 6 C SA == plain reference, cut recount, GPU == C, tabu batch == tabu_c), idle, tabu1, sa1,
tabu6, sa6, gsa. Output: ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run7_n60, summary.txt, run7_n60_results.tgz.

Before you start (text console): sudo systemctl isolate multi-user.target, then sudo jetson_clocks, then
  cd ~/edge_kit/run7_n60 && nohup setsid bash run_n60.sh > /dev/null 2>&1 &
Done when status.txt ends with N60-RUN-FINISHED (about 10 minutes).
