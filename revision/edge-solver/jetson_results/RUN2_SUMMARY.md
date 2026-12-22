# Run 2 (2026-12-15, same board state, oc3 0 events). Raw: ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/results_v2/ and ~/edge_kit/v2/mimo_kit/results_tabu/
Verify 30/30 (C v2 == paper tabu; GPU == C). MIMO GPU == CPU ref: 0 spin mismatches.

## C tabu v2, 1 core (ms / eta), paper numba in brackets
| N | 0.5N | 1.0N | 2.4N | 6.4N |
|---|---|---|---|---|
| 100 | 0.055/0.925 [0.073] | 0.062/0.967 [0.074] | 0.087/0.990 | 0.157/0.996 |
| 500 | 0.30/0.908 [0.77] | 0.46/0.956 [1.11] | 0.88/0.979 | 2.07/0.987 |
| 1000 | 1.02/0.913 [3.11] | 1.61/0.949 [4.83] | 3.19/0.969 | 7.65/0.979 |
| 2000 | 3.82/0.911 [12.4] | 6.12/0.956 [18.1] | 12.1/0.968 | 29.1/0.975 |
| 3000 | 8.54/0.915 [27.5] | 13.7/0.954 [40.5] | 27.1/0.974 | 65.0/0.985 |
| 4500 | 19.1/0.917 [64.4] | 30.8/0.956 [93.6] | 60.9/0.973 | 145/0.982 |
6 cores ms/solve at 1.0N: 0.011/0.097/0.325/1.28/2.56/5.52 (N=100..4500).

## MIMO, one 100 MHz/30 kHz slot (39,312 problems), Orin Nano
| Detector | BER (10 dB) | GPU slot ms | real-time MHz | 6-core CPU slot ms |
|---|---|---|---|---|
| 16x16 SB K=50 (fused, run of 12-14) | 0.0095 | 6.12 | 8.2 | n/a |
| 16x16 SB K=25 | 0.0138 | 3.44 | 14.5 | |
| 16x16 tabu M=8 | 0.0150 | 2.51 | 19.9 | 13.5 |
| 16x16 tabu M=16 | 0.0118 | 3.41 | 14.7 | 21.5 |
| 16x16 tabu M=32 | 0.0079 | 5.45 | 9.2 | 37.0 |
| 16x16 tabu M=64 | 0.0056 | 9.78 | 5.1 | 67.3 |
| 32x32 SB K=50 | 0.0039 | 24.0 | 2.1 | |
| 32x32 tabu M=32 | 0.0064 | 14.7 | 3.4 | 81.9 |
| 32x32 tabu M=64 | 0.0041 | 19.5 | 2.6 | 140 |
MMSE BER 0.052/0.051. Single-problem GPU latency: 36 us (N=32, M=32), 82 us (N=64, M=64); floor 23/50 us at M=0.
CPU MIMO tabu code is a scalar reference (not SIMD-tuned).
