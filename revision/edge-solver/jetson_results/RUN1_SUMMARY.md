# Run 1 (2026-12-15, the Jetson, MAXN_SUPER, GPU 1020 MHz, CPU 1.728 GHz, oc3 0 events)
Raw CSVs on the Jetson: ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/results/ (edge_results.tgz sha256 56b05c8b...). cpu1.csv copied here.
Verify: C tabu == paper numba tabu move for move (6/6); GPU chains == C tabu (24/24, N=1000 and 4500, 128/256/512 threads).

## 1-core tabu (C v1, mean of 10 g{N}_50 graphs; ms / eta)  [paper numba tabu in brackets]
| N | 0.5N | 1.0N | 2.4N | 6.4N |
|---|---|---|---|---|
| 500 | 0.38/0.908 [0.76] | 0.62/0.956 [1.12] | 1.27/0.979 [2.07] | 3.10/0.987 |
| 1000 | 1.39/0.913 [3.10] | 2.34/0.949 [4.78] | 4.89/0.969 [8.64] | 12.1/0.979 |
| 2000 | 5.39/0.911 [12.3] | 9.18/0.955 [18.2] | 19.4/0.968 [33.5] | 48.3/0.975 |
| 3000 | 12.1/0.915 [27.3] | 20.6/0.954 [40.5] | 43.6/0.974 [77.0] | 109/0.985 |
| 4500 | 27.2/0.917 [64.9] | 46.8/0.956 [95.9] | 99.0/0.973 [180] | 247/0.982 |
GPU SB (cc FP16 K=52, graph) to eta 0.90 for reference: 2.62/8.49/17.0/40.7 ms at 1000/2000/3000/4500.

## Throughput, ms per solve at 1.0N moves (eta ~0.95)
| N | 1 core | 6 cores | GPU tabu best (B, threads) |
|---|---|---|---|
| 100 | 0.064 | 0.011 | 0.0041 (512,128) |
| 500 | 0.62 | 0.125 | 0.037 (512,128) |
| 1000 | 2.34 | 0.47 | 0.112 (512,128) |
| 2000 | 9.18 | 1.99 | 0.46 (256,256) |
| 3000 | 20.6 | 3.71 | 1.10 (128,256) |
| 4500 | 46.8 | 9.10 | 2.53 (64,512) |
GPU tabu ~3.6-4.3x over 6 cores. Single chain (B=1) ~ same as 1 core (2000: 8.9 vs 9.2 ms; 4500: 37.5 vs 46.8).
GPU replicas of one problem (R=8, share A): N=2000 1.0N 11.8 ms eta_best 0.960; N=4500 6.4N 310 ms eta_best ~0.99.

## Hybrid (GPU SB K0 iters + C tabu on 1 core), mean of 10 seeds
- eta ~0.90-0.95: plain tabu wins or ties at every N (SB cost: 1.1/3.2/6.5/14.8 ms for K0=10 at 1000/2000/3000/4500).
- eta ~0.97, N>=2000: hybrid slightly faster: 2000 K0=52+1.0N 17.1 ms (0.969) vs tabu 2.4N 19.4 ms (0.968); 3000 K0=30+1.0N 31.6 ms (0.969) vs 43.9 (0.974)/30.7 at 1.6N (0.966); 4500 K0=52+1.0N 85.2 (0.9725) vs 98.7 (0.973). Gain <=1.3x.
