# Jetson run 5 (2026-12-15 evening local, the Jetson, MAXN_SUPER, GPU 1020 MHz pinned, CPU 1.728 GHz, oc3 49565 start=end)
Two runs: 5a (device-side kit, ~/edge_kit/run5, run5_results.tgz sha 9fe019fe...) and 5c (fused SB kit edge-solver/run5/, ~/edge_kit/run5c, sweep_out/edge/run5c/run5_results.tgz sha 254ce22e...). Raw data only on the Jetson.
Idle VDD_IN 5.85-5.91 W.

## Fused single-kernel SB (sb_fused.cu, cooperative persistent kernel, FP32 state, K=52 cc, 1 agent), eta vs OLD refs
| N | fused 1-bit p50 ms | fused int8 | PyTorch graph FP16 (run 3 / 5c p99 run) | tabu 1 core 0.5N | fused vs tabu |
| 100 | 0.235 (256 thr) | 0.213 | 0.92 | 0.055 | tabu 4.3x faster |
| 500 | 0.458 | 0.495 | - | - | - |
| 1000 | 0.694 | 0.970 | 2.60 | 1.007 | SB 1.45x faster |
| 2000 | 1.995 | 3.98 | 8.17 | 3.83 | SB 1.9x |
| 3000 | 3.83 | 7.63 | 16.7 | 8.58 | SB 2.2x |
| 4500 | 9.47 | 13.99 | 40.2 | 19.0 | SB 2.0x |
eta at K=52: 0.898-0.906 (same as PyTorch). p99/p50 <= 1.02 except 3000 (one outlier). Fused is 3.8-4.2x faster than the PyTorch CUDA graph. Device pack of a dense uint8 matrix to bits: 0.05-0.65 ms (not in the timed region, like tabu's int8 cast).
=> The paper's latency headline (1-core tabu beats GPU SB 1.9-2.5x) is OVERTURNED from 1000 nodes: an equally optimized SB kernel beats 1-core tabu 1.5-2.2x. Tabu still wins at 100 nodes.

## Throughput/energy at eta~0.91 (fused SB batched, best P) vs GPU tabu (run 3)
| N | fused SB ms / mJ per solve | GPU tabu ms / mJ | GPU tabu advantage |
| 1000 | 0.468 / 6.9 | 0.0675 / 1.01 | 6.9x / 6.8x |
| 2000 | 1.77 / 23.4 | 0.275 / 3.89 | 6.4x / 6.0x |
| 3000 | 3.84 / 48.7 | 0.674 / 8.83 | 5.7x / 5.5x |
| 4500 | 8.97 / 131 | 1.48 / 19.6 | 6.1x / 6.7x |
(was 21-27x / 29-35x against PyTorch SB). Int8 matrix mode draws 17-19 W vs 12-15 W and costs ~2x the energy of 1-bit.

## int8 tensor-core bSB (torch._int_mm, 32 agents): 2.2-2.6x SLOWER than FP16 at the same eta (4500 K=832: 1318 vs 586 ms). No gain; quality unchanged.

## 5a: references, TTS99, tenure, SA, other classes
- Old reference cuts were low: eta scale old->best-known 0.999 / 0.995 / 0.989 at 1000 / 2000 / 4500 (run 4 bSB "1.0049" -> ~0.998 vs best-known).
- TTS99 vs best-known (fastest config per family, ms): eta>=0.95 at 4500: tabu 1 core 61, SA 74, GPU tabu 139, SB 153. eta>=0.99: 1000: SB 13 / GPU tabu 99 / SA 111 / tabu 533; 2000: 52 / 1122 / 1656 / 5626; 4500: 586 / 121,644 / 13,882 / 471,855. eta>=0.995 at 4500: only SB (586 ms).
- Tabu tenure max(10, N/100) is too short; N/20 best: 32N moves 0.980->0.992 (4500), 0.978->0.990 (2000). Still below bSB K=832 (0.998).
- SA (T0 = 0.5x scale estimate) beats 1-core tabu at matched time (4500: SA 256 sweeps 0.985 in 232 ms vs tabu 16N 0.977 in 349 ms).
- Dense +-1 and sparse p=0.1 at 1000/2000: same ranking (bSB 0.998-0.9998, SA 0.985-0.992, tabu 32N 0.975-0.984).
- p99/median <= 1.02 (SB, tabu), ~1.02 SA; 5c: <= 1.05 SB graph, <= 1.15 tabu.
- Energy above idle is 42-46% (6-core tabu), 56-61% (GPU tabu), 56-69% (SB) of VDD_IN energy.

## N=60 vs Dee & Moazeni CIM chip (>=0.93 of ground state, 0.6 us, 10.8 mW, ~6.5 nJ)
Ground states: best of 3000 tabu restarts (cloud) and 50 restarts on the Jetson agree for all 100 graphs.
| method | time per solve | success >=0.93 | energy per solve (above idle) | energy vs chip |
| 6-core tabu 0.25N (5a) | 0.70 us aggregate | 99.9% | 6.8 uJ (2.7) | ~1000x (~400x) |
| GPU tabu 20 moves, 4100 batch (5c) | 0.66 us | 100% | 9.3 uJ (5.5) | ~1400x (~840x) |
| 1-core tabu 20 moves (5c) | 4.9 us latency | 100% | 34 uJ (5.1) | |
| fused SB 1 problem K=20 | 105 us (launch-bound) | 100% | | |
| fused SB 4100 batch K=30 | 19.7 us | 100% | 208 uJ | |
Single-solve latency: chip 0.6 us vs best Jetson 4.1-4.9 us (1 core). Sub-us on the Jetson only in aggregate over thousands of solves.
