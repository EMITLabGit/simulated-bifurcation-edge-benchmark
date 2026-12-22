# Jetson run 3 (2026-12-15, the Jetson, MAXN_SUPER, GPU 1020 MHz, CPU 1.728 GHz, oc3 44333 start=end)
Raw: ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run3_results.tgz (sha256 f7bdbbff...f0ec), Jetson only.
Patch: bench_full.py gputabu try/except for OOM (never fired in rerun); gputabu+sbbatch rerun in fresh process. sbbatch skipped P=16 at N>=2500 and P=8,16 at 4500 (OOM). CPU power windows short (rougher).
Idle VDD_IN 5.82 W.

## Equal quality, eta ~0.91 (SB cc K=52 vs tabu 0.5N), latency ms
| N | SB cc fp16 1 agent | tabu 1 core 0.5N | ratio |
|---|---|---|---|
| 100 | 0.92 | 0.055 | 17x |
| 1000 | 2.59 | 1.03 | 2.5x |
| 2000 | 8.17 | 3.84 | 2.1x |
| 3000 | 16.7 | 8.58 | 1.9x |
| 4500 | 40.3 | 19.1 | 2.1x |

## Equal quality eta ~0.91, throughput (ms/solve) and energy (mJ/solve, VDD_IN)
| N | SB batched best | 6-core tabu | GPU tabu best | GPU tabu vs SB time / energy |
|---|---|---|---|---|
| 1000 | 1.66 / 29.6 | 0.226 / 2.35 | 0.0675 / 1.01 | 25x / 29x |
| 2000 | 6.11 / 116 | 0.854 / 8.69 | 0.275 / 3.89 | 22x / 30x |
| 3000 | 14.3 / 266 | 1.67 / 15.7 | 0.674 / 8.83 | 21x / 30x |
| 4500 | 40.2 / 681 | 3.68 / 37.4 | 1.48 / 19.6 | 27x / 35x |

## High quality: bSB 32 agents K=416 vs tabu 1 core 6.4N (largest budget)
| N | bSB eta / ms | tabu eta / ms |
|---|---|---|
| 1000 | 0.993 / 17.7 | 0.979 / 7.6 |
| 2000 | 0.994 / 52 | 0.975 / 29 |
| 3000 | 0.996 / 111 | 0.985 / 65 |
| 4500 | 0.996 / 298 | 0.982 / 146 |
Tabu eta plateaus ~0.98 (single chain, no restarts); multi-agent bSB is the only method reaching >=0.99 at N>=1000. GPU tabu not run beyond 2.4N.

## MIMO, one 5G slot (39,312 problems), ms/slot and energy (ms x VDD_IN)
| config | ms/slot | W | mJ/slot | gap to 0.5 ms |
|---|---|---|---|---|
| 16x16 GPU tabu M=8 | 2.52 | 11.3 | 28 | 5.0x |
| 16x16 GPU tabu M=32 (BER 0.0079 @10 dB) | 5.45 | 11.9 | 65 | 10.9x |
| 16x16 SB Y4_PT8 K=25 | 3.44 | 13.7 | 47 | 6.9x |
| 16x16 SB K=50 best (BER 0.0095) | 6.13 | 13.3 | 82 | 12.3x |
| 16x16 6-core tabu M=8 | 14.4 | 10.2 | 147 | 29x |
| 32x32 GPU tabu M=16 | 12.7 | 9.46 | 120 | 25x |
| 32x32 GPU tabu M=64 (BER 0.0041) | 19.5 | 10.8 | 211 | 39x |
| 32x32 SB Y4_PT8 K=25 | 13.5 | 12.6 | 169 | 27x |
| 32x32 SB K=50 best (BER 0.0039) | 24.0 | 12.8 | 307 | 48x |
BER for M=8/16 and K=25 not measured in run 3 (only time/power).

## MIMO matched-BER (cloud BER at 10 dB, B=4000, same tabu/SB rules)
16x16: tabu M=8 0.0162, M=16 0.0125, M=32 0.0088; SB K=25 0.0141, K=50 0.0103.
32x32: tabu M=16 0.0082, M=32 0.0064, M=64 0.0037; SB K=25 0.0071, K=50 0.0040.
At matched BER the two are close: 16x16 BER~0.013 tabu M=16 3.41 ms (40 mJ) vs SB K=25 3.44 ms (47 mJ); BER~0.009-0.010 tabu M=32 5.45 ms vs SB K=50 6.13 ms. 32x32 BER~0.007 SB K=25 13.5 ms vs tabu M=32 14.7 ms (SB slightly faster); BER~0.004 tabu M=64 19.5 ms vs SB K=50 24.0 ms.
Gap to the 0.5 ms slot at BER ~0.01: 16x16 ~7x, 32x32 (BER ~0.004) ~39x. Neither solver closes it.
