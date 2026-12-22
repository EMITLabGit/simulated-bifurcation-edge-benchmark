# K-best sphere decoder on the Jetson (2026-12-20, 13:17-13:25 PST run, quiet board)
Kit: edge-solver/kbest_kit (private repo) = ~/edge_kit/kbest_kit. Archive kbest_results.tgz sha256 ec637777cba608f393d1622a229bb956eedd1c0825a2e4e17aa8bae07149c51e (1.0 MB, copy in ~/edge_kit/kbest_quiet_1317_copy/ on the Jetson).
Board: text console 13:15-13:37 (last -x), run_kbest.sh clock gate passed (no ABORT/FORCE). A second run started 13:37 with the desktop back and clocks unlocked: NOT usable (e.g. q32 K=16 GPU 87-89 ms vs 69-72 ms).
Checks: C double == Python ber/kbest.py 25/25 PASS; CPU float == C double and GPU == CPU float, 0/39312 problems differ in all 9 configs (27 verify lines).
One slot = 39,312 problems (273 RB x 144), real-valued model, sorted QR, breadth-first K-best. GPU: one thread per problem. Slot budget 0.5 ms.

| Config | K | BER | 1 core (ms/slot) | 6 cores | GPU best (threads/block) | GPU / slot budget |
|---|---|---|---|---|---|---|
| 16x16 QPSK, 10 dB | 8 | 0.0093 | 654 | 110 | 22.5 (32) | 45x |
| 16x16 QPSK | 16 | 0.0050 | 1424 | 238 | 69.3 (64) | 139x |
| 16x16 QPSK | 64 | 0.0035 | 6546 | 1100 | 625 (32) | 1250x |
| 32x32 QPSK, 10 dB | 8 | 0.0322 | 1830 | 306 | 87.2 (64) | 174x |
| 32x32 QPSK | 16 | 0.0162 | 3858 | 648 | 228 (64) | 456x |
| 32x32 QPSK | 64 | 0.0045 | 17704 | 2966 | 2058 (32) | 4116x |
| 16x16 16-QAM, 24 dB | 8 | 3.1e-5 | 863 | 145 | 33.4 (32) | 67x |
| 16x16 16-QAM | 16 | 0 | 1994 | 334 | 112 (32) | 224x |
| 16x16 16-QAM | 64 | 0 | 11106 | 1867 | 1219 (32) | 2439x |

Against the Ising detectors (paper Table targets): 16x16 QPSK at BER ~0.01, GPU tabu 3.41 ms vs K-best K=8 22.5 ms (6.6x slower). 32x32 at BER 0.004-0.007, Ising 13.5-19.5 ms vs K-best K=64 2058 ms (~100-150x slower).
Caveat: plain one-thread-per-problem K-best (insertion sort, K<=64); GPU only 4.9x (K=8) to 1.4x (K=64) faster than 6 cores. Published GPU K-best uses parallel sorting across threads; this is a baseline, not an optimized K-best.
