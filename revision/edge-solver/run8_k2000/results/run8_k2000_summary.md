# Run 8: K2000 on the Jetson Orin Nano (2026-12-21, 14:39-14:44 PST)

The board was quiet (GPU load 0, CPU 0%), in MAXN_SUPER with the GPU at 1020 MHz and the CPUs at 1728 MHz. Checks passed 50/50, and the over-current counter stayed at 0 in every section. Idle VDD_IN was 5.82 W. The results tgz has sha 857e646b... and is stored only on the Jetson, in sweep_out/edge/run8_k2000_results.tgz. The best cut found was 33,332, below the best-known 33,337.
Target: cut >= 33,000. TTS99 = t if p >= 0.99, otherwise t * ln(0.01)/ln(1-p). E99 = VDD_IN x TTS99.

## Best per method, time to solve ONE problem (latency TTS99)
| Method | Config | p (n) | TTS99 ms | VDD_IN W | E99 mJ (above idle) |
|---|---|---|---|---|---|
| GPU SB (bSB FP16, CUDA graph) | 32 agents, K=100 | 0.98 (100) | 16.3 | 16.4 | 268 (173) |
| GPU SB | 8 agents, K=150 | 1.00 (100) | 18.3 | 16.2 | 296 |
| SA, 6 cores as one batch of 6 chains | 300 sweeps | 1-(1-0.567)^6 = 0.993 | ~29.8 (est.) | 11.7 | ~348 |
| SA, 1 core | 700 sweeps | 0.967 (30) | 77.8 | 7.3 | 567 |
| GPU tabu, best of 16 chains | 16N moves | 1.0 (10) | 157 | 11.2 | 1764 |
| Tabu, 1 core (tenure N/20) | 16N moves | 0.40 (30) | 635 | 6.7 | 4229 |

## Throughput (many independent K2000 solves queued)
In aggregate, six-core SA at 700 sweeps takes 10.9 ms per attempt, which gives an expected 14.8 ms and 173 mJ per solution (87 mJ above idle). This is not a single-problem latency. The analysis script labels this row "fastest", which is wrong for a latency comparison.

## Against published K2000 results (Jetson = GPU SB, 16.3 ms, 268 mJ)
| System | TTS99 | Power | Energy | Jetson is |
|---|---|---|---|---|
| FPGA bSB, Toshiba (Goto 2021) | 0.26 ms | - | - | 63x slower |
| FPGA annealer, Alveo V80 (preprint) | 0.05 ms | 108 W | 5.4 mJ | 327x slower, 50x more energy |
| Same annealer, GH200 GPU | 0.114 ms | 382 W | 43 mJ | 143x slower, 6.2x more energy |
| STATICA, 2000-spin projection | 1.5 ms | ~2 W | ~3 mJ | 11x slower, 89x more energy |
| DSSA 28 nm (post-layout) | 2.7 ms | 0.32 W | 0.86 mJ | 6x slower, 310x more energy |
| Coherent Ising machine (TTT) | 1100 ms | - | - | 67x faster |
| SSA on RTX 2080 Ti | 3851 ms | 52.8 W | ~203 J | 236x faster, ~760x less energy |
| CPU SA (D-Wave neal) | 17,693 ms | - | - | ~1100x faster |

## Notes
- On K2000, SB beats SA and tabu on latency, which is the reverse of the dense 0/1 benchmark at η about 0.91. Tabu is weak on this ±1 spin glass: even the GPU version needs 16N moves.
- SA schedule check on K2000: T0 = 0.5√N is best or tied at 1000 sweeps, and the T1 setting makes no clear difference. The kit's schedule stands.
- The SA and 1-core tabu success rates come from 30 runs and GPU tabu from 10, so they are rough. SB used 100 replays.
