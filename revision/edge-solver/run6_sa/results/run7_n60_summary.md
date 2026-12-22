# Run 7: SA on the 60-node CIM task (Jetson, 2026-12-20 14:06-14:08 PST)
Quiet board: text console 14:04-14:16 (last -x), GPU clocks locked 1020 MHz, MAXN_SUPER. Results tgz sha256 637b60b70dddaefe6cbe70083f9f21ff6ddce01e5a097efbd73673239ca2e15f (on the Jetson, sweep_out/edge/run7_n60_results.tgz). Kit: private repo edge-solver/run7_n60.
Checks 17/17 PASS (SA batch == run 6 C SA == plain reference; cut recount; GPU SA == C SA; tabu batch == tabu_c).
Control: 1-core tabu with run 5's inputs: success/ratio IDENTICAL to run 5 at 5/10/20/30/60 moves, times x1.002-1.017.
Task: 100 graphs, N=60, p=0.5; success = cut >= 0.93 x ground state. Chip: 0.6 us, 6.5 nJ. Idle VDD_IN 6.393 W.

Cheapest budget with >= 99.9% success:
| method | budget | time per solve | energy (VDD_IN) | above idle |
|---|---|---|---|---|
| tabu, 1 core | 20 moves | 4.95 us | 35.3 uJ | 3.59 uJ |
| SA, 1 core | 3 sweeps | 4.86 us | 34.7 uJ | 3.69 uJ |
| tabu, 6 cores | 20 moves | 0.87 us aggregate | 8.96 uJ | 3.42 uJ |
| SA, 6 cores | 3 sweeps | 0.85 us aggregate | 8.90 uJ | 3.47 uJ |
| GPU SA, 4100 chains | 3 sweeps, 32 thr | 9.96 us | 86.7 uJ | 23.1 uJ |
Near misses: tabu 15 moves 99.8% (1 core 4.05 us; 6 cores 0.71 us, 7.37 uJ); SA 2 sweeps 99.4% (6 cores 0.68 us, 7.10 uJ).
Paper's earlier best (run 5): tabu 1 core 4.1 us latency; 6-core tabu 0.25N 6.8 uJ (run 5a harness, 99.9%).
