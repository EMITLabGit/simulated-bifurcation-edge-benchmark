# Jetson results: MIMO-SB kit (2026-12-14, the Jetson, Orin Nano 8 GB, MAXN_SUPER, GPU at 1020 MHz)

The run took about 2.5 min. `jetson_clocks` was not run because it needs sudo, but the GPU minimum and current clocks both read 1020 MHz.
Raw files are on the Jetson in `~/mimo_kit/mimo/results/` and `mimo_results_with_torch.tar.gz`.

## Correctness
GPU vs CPU reference: 0 spin mismatches in all 5 thread layouts of all 3 cases. GPU BER equals numpy-SB BER exactly.

## Summary
| Case | BER SB | BER MMSE | 1 problem, K=50 (wall median) | us/iter (host fit) | Full 100 MHz slot, best | Real-time BW |
|---|---|---|---|---|---|---|
| q16 QPSK 16x16 10 dB, K=50 | 0.00946 | 0.0522 | 22.6 us | 0.170 (+14.2 fixed) | 6.12 ms (658 GFLOP/s) | 8.2 MHz |
| q16, K=25 | (CPU: 0.0138) | | | | 3.44 ms | 14.5 MHz |
| q32 QPSK 32x32 10 dB, K=50 | 0.00386 | 0.0512 | 36.0 us | 0.334 (+16.8) | 24.0 ms (671 GFLOP/s) | 2.1 MHz |
| q32, K=25 | | | | | 13.5 ms | 3.7 MHz |
| m16 16QAM 16x16 20 dB reg, K=100 | 0.0551 | 0.0630 | (K=100) 49.5 us | 0.336 | 43.6 ms | 1.1 MHz |

- The per-iteration target of 10 us is met with 30 to 60x margin.
- Achieved compute is 0.59 to 0.79 TFLOP/s, about 28 to 38% of FP32 peak. That is below the 40 to 55% assumed in REPORT.md, so the estimate there was optimistic.
- PyTorch per-op loop (N=64, 1 problem, K=50): 574 us/iter eager, 24.7 us/iter with a CUDA graph, and 0.33 us/iter fused. The whole solve takes 28.7 ms eager, 1.24 ms with the graph and 0.036 ms fused.
- The PyTorch step needs `~/pytorch_venv`, because the system Python lacks libcudnn.so.8.
- RAM peaked at 7.2 of 7.6 GB during problem generation.
- Not included in the timings: building J and h from H, and host-to-device copies.

## Against the go/no-go rule (16x16 QPSK, K=50, at least 10 MHz)
Missed: 8.2 MHz. It passes only at K=25 (14.5 MHz), where BER rises from about 0.011 to 0.014, still about 4x better than MMSE.
