# SB for MIMO detection on the Jetson Orin Nano: feasibility (2026-12-14)

## Verdict

1. **The 10 us/iteration target is the wrong bar.** A fused kernel should clear it by about 25 to 100x. That is an estimate: no GPU was available here, and the kit measures it. Meeting it is therefore not a contribution.
2. **The real bar is throughput.** A 100 MHz / 30 kHz slot holds about 39k detection problems, all due within 0.5 ms. The FP32 kernel on the Orin Nano most likely covers only about 10 to 15 MHz of that for 16x16 QPSK, and about 3 to 7 MHz for 32x32. Full 100 MHz would need a tensor-core version.
3. **The BER gain exists only for QPSK when the number of transmit streams is close to the number of receive antennas.** For 16-QAM, SB with the standard spin mapping is worse than MMSE at mid-to-high SNR, which is where 16-QAM is actually used.
4. **Recommendation:** run the 15-minute kit. As a standalone paper this is weak. It is worth a short application section in the SB paper, or a follow-up only if the measured FP32 throughput is at least about 10 MHz and you are willing to build the tensor-core kernel.

## What was built and checked (CPU only; no GPU in this container)

- **Mapping** (`mimo_ising.py`):
  - real-valued model;
  - QPSK maps 1 spin per real dimension;
  - 16-QAM maps 2 spins per real dimension (x = (2 s1 + s2) / sqrt(10), Gray bits);
  - regularised variant: + lambda ||x - x_MMSE||^2, which keeps the same Ising form.
- **Correctness** (`test_mapping.py`, passes):
  - Ising energy equals the ML cost minus a constant on random spins;
  - the sphere decoder agrees with brute-force ML on 200/200 frames (QPSK 3x3 and 16-QAM 2x2).
- **Kernel** (`sb_mimo.cu`):
  - compiles for sm_87 with CUDA 12.0: 77 to 128 registers, 0 spills;
  - its CPU reference (same update and accumulation order) matches the numpy SB bit for bit on 2,880 to 39,312 problems (spin agreement 1.00000);
  - the block-to-problem index mapping is checked by emulation for every layout;
  - the GPU path itself has not been run: `verify` on the Jetson is the first real test.
- **FP16 check**: rounding J and x to FP16 for the matvec (what tensor cores would do) gives identical BER for 16x16 and 32x32 QPSK. So a tensor-core kernel is numerically safe.

## BER (i.i.d. Rayleigh, 2000 frames/point, `ber_cpu.csv` / `ber_cpu.png`)

SNR needed for BER 1e-2, single-agent bSB, dt = 1.0:

| Config | MMSE | SB K=25 | SB K=50 | SB K=100 | ML |
|---|---|---|---|---|---|
| QPSK 16x16 | ~16.5 dB | 10.4 | 9.9 | 9.6 | 8.8 |
| QPSK 32x32 | ~16.5 dB | 9.4 | 8.9 | 8.7 | n/a (intractable) |
| QPSK 16x32 (Nr = 2Nt) | ~7 dB | | 5.0 | | 4.9 |
| 16-QAM 16x16 | >26 dB (2.3e-2 at 26 dB) | | | never (floor ~0.1; worse than MMSE above 14 dB) | 24.1 |

- **Square QPSK:** about 6.5 to 7.5 dB gain over MMSE, within about 1 dB of ML. At 32x32 and 12 dB, SB's BER is 3.4e-4 against 3.2e-2 for MMSE. SB keeps 90% of its gain at K = 25.
- **Nr = 2Nt:** SB matches ML, but ML itself is only about 2 dB better than MMSE. Real massive-MIMO uplinks look like this or have even more receive antennas, so the gain shrinks there.
- **16-QAM:** plain SB has an error floor (consistent with Zhang & Zheng 2022). Regularisation toward MMSE plus 8 agents beats MMSE only at 14 to 22 dB, by at most about 1.5x in BER, at 8x the cost. Not worth it.

## Latency and throughput estimate (Orin Nano 8 GB, MAXN_SUPER, 8 SMs x 128 FP32 lanes, 1.02 GHz, about 2.1 TFLOP/s FP32)

**Single problem, fused kernel:**
- one iteration is a 32x32 or 64x64 matvec from registers and shared memory plus one `__syncthreads`, about 100 to 400 cycles, so roughly 0.1 to 0.4 us;
- K = 50 should take about 5 to 20 us of kernel time, plus 10 to 30 us for launch and sync;
- compare with the current 0.34 ms per iteration in the PyTorch loop, where nearly all of the time is per-op launch overhead.

**Whole slot** (39,312 problems; cost 2 N^2 K FLOP each). Efficiency of 40 to 55% of FP32 peak assumed: one shared-memory load per 4 FMAs, plus per-iteration update overhead.

| Case | TFLOP/s needed for 100 MHz in 0.5 ms | Likely real-time bandwidth, FP32 kernel | With FP16 tensor cores (~17 TFLOP/s dense, 30-50% eff.; uncertain) |
|---|---|---|---|
| 16x16 QPSK, K=50 | 8.1 | ~10-14 MHz | ~60-100 MHz |
| 32x32 QPSK, K=25 | 16.1 | ~5-7 MHz | ~30-50 MHz |
| 32x32 QPSK, K=50 | 32.2 | ~3-4 MHz | ~15-25 MHz |
| 16x16 16-QAM, K=100 | 64.4 | ~1.5 MHz | (no BER benefit anyway) |

**Comparison point:** applying a per-PRB MMSE filter costs about 2 kFLOP per RE for 16x16, against about 100 kFLOP for SB at K = 50. MMSE runs the full 100 MHz on this board with room to spare.

## Related prior work

- Zhang & Zheng (Huawei), *Simulated Bifurcation Algorithm for MIMO Detection*, arXiv 2210.14660: SB for QPSK and 16-QAM, regularised SB, error floor.
- Takabe et al., *Deep Unfolded SB for Massive MIMO*, arXiv 2306.16264.
- Singh & Jamieson (Princeton), *MMGaP*, arXiv 2510.01579: GPU-run physics-inspired MU-MIMO detection against 5G slot deadlines on A100s. It needs about 30 A100s for 100 MHz at 30 kHz.
- Kim et al. (MobiCom '21) and Singh et al. (TWC '22), already flagged.

The only differentiator left is "single edge board, X MHz in real time". That claim needs a measured X and the same-board MMSE and K-best numbers next to it.

## Next step depending on the Jetson numbers

- **If the 16x16 QPSK slot fits K = 50 for 10 MHz or more:** write the PRB-batched tensor-core kernel. J (N x N, shared per PRB) times X (N x 144) per iteration maps directly to `mma.sync`, and FP16 is shown safe above. Add K-best and LMMSE on the same board as baselines.
- **Otherwise:** keep MIMO as a one-paragraph application note in the SB paper (latency met, throughput limited), and do not start a new paper.
