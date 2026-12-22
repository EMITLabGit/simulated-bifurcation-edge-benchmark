# Jetson run 4 (overnight 2026-12-15/16, 00:17-00:30 board time). Raw: ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run4_results.tgz sha256 ee638e8b...a37f (Jetson only). No code changes, no skips.
oc3 rose for the first time: hiq_sb +13 (128-agent rows only), agents +5219 (512/2048 agents at N>=2000). All other sections 0.
High quality, mean of 5 graphs (best eta of ensemble / ms):
| N | tabu 1 core 32N | GPU tabu best of 64, 32N | bSB 32 agents K=832 (best) | bSB K=832 mean agent |
| 1000 | 0.981/36 | 1.000/258 | 1.000/35 | 0.998 |
| 2000 | 0.983/138 | 1.000/735 | 1.004/102 | 1.000 |
| 3000 | 0.988/306 | 1.002/1621 | 1.007/218 | 1.003 |
| 4500 | 0.991/683 | 1.000/4948 | 1.009/586 | 1.005 |
=> above eta 0.99, bSB 7-8x faster than best tabu and better. bSB K=1664 reaches 1.013 best at 4500 -> reference ~1.3% of gap below best known.
Graph-mode agents (cc FP16 K=52, median ms): N=1000: 1:2.55 8:2.30 32:2.79 128:4.04 512:13.4 2048:60.8; N=2000: 8.21/7.53/8.12/12.7/39.1/164; N=4500: 40.1/36.3/44.8/58.2/179/703. Free batch (<=1.15x) = 32 agents from 1000 nodes. Mean eta 0.90 at all sizes; best-of-32 ~0.92.
6-core tabu long windows (2.8-6.1 s): within a few % of run 3. 0.5N ms/mJ: 1000 0.213/2.26, 2000 0.763/8.18, 3000 1.62/17.4, 4500 3.58/38.5.
MIMO cpu6 long windows: q16 M=8 14.3 ms @9.63 W (138 mJ); q32 M=64 148 ms @9.57 W.
