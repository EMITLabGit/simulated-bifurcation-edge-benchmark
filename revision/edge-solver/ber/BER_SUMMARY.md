# MIMO BER vs SNR (cloud CPU, 2026-12-15)
Uncoded, Rayleigh i.i.d., Nt=Nr. 128,000 bits per point (16x16 QPSK B=4000, others B=2000), so BER below ~3e-5 rests on 1-4 errors.
Detectors: MMSE; SB = bSB constant field, K=50, dt=1 (same as sb_mimo.cu); tabu = MMSE start, M=N or 2N flips, tenure N/8 + U{0,1,2} (same rules as tabu_mimo.cu); ML = sphere decoder, 200k-node cap.
ML is valid only where capped fraction is small: 16x16 QPSK >= 8 dB, 16QAM >= 24 dB. 32x32 ML is unusable (96-15% capped) and is omitted.

Key points
- 16x16 QPSK: tabu 2N tracks ML within ~1 dB down to BER 1e-3 (12 dB: 1.1e-3 vs ML 4.1e-4). SB K=50 floors at ~5-6e-4 from 16 dB up; tabu M=N reaches 9e-5 at 20 dB.
- 32x32 QPSK: tabu 2N best at every SNR >= 6 dB (12 dB: 1.0e-4 vs SB 4.8e-4 vs MMSE 3.2e-2).
- 16x16 16QAM (N=64 spins): SB fails (floor ~0.11, worse than MMSE above 14 dB). Tabu 2N ~= ML at 26-28 dB (5.7e-3 vs 5.7e-3 at 28 dB).
- Below ~4 dB every detector is ~MMSE; Ising detection only pays at medium/high SNR.
Files: ber_qpsk16.csv, ber_qpsk32.csv, ber_qam16.csv, ber_sweep.py.

## 32x32 QPSK ML (added overnight 2026-12-15, ml32.py, ber_qpsk32_ml.csv)
Sphere decoder with sorted-QR ordering and initial radius from the best of 4 tabu runs at 4N; node cap 2M. Same channels as ber_qpsk32.csv.
Capped fraction: 6 dB 87%, 8 dB 39%, 10 dB 2.4%, 12 dB 0.05%, >=14 dB 0. Where capped, the result is the best point found (an upper bound on ML BER), so ML is exact only from 10 dB.
| SNR | MMSE | tabu 2N | ML | tabu 2N == ML (fraction of problems) |
| 10 | 5.2e-2 | 2.35e-3 | 1.61e-3 | 0.994 |
| 12 | 3.2e-2 | 1.02e-4 | 1.02e-4 | 1.000 |
| 14 | 1.9e-2 | 7.8e-6 | 7.8e-6 | 1.000 |
Tabu with 2N flips is ML on every problem from 12 dB, and within 1.5x of ML BER at 10 dB.

## 2026-12-16: exact ML fix and K-best baseline
**Correction.** The 16x16 16QAM "ML" column in ber_qam16.csv is wrong: that sphere decoder had no column sorting and a 200k-node cap, and 3 to 54% of problems were capped, which returned poor points. mlfix.py (SQRD ordering, initial radius = better of K-best K=64 and tabu 2N, 2M-node cap, 0 problems capped) gives exact ML on the same channels (ml_qam16.csv, ml_qpsk16.csv).
| 16x16 16QAM | MMSE | tabu 2N | true ML | old "ML" |
| 20 dB | 6.4e-2 | 4.2e-2 | 3.1e-5 | 2.9e-2 |
| 24 dB | 3.2e-2 | 1.6e-2 | 0 (128k bits) | 1.3e-2 |
| 28 dB | 1.4e-2 | 5.7e-3 | 0 | 5.7e-3 |
Tabu does NOT match ML on 16QAM. More flips barely help (tq.py: 16N flips at 28 dB 4.9e-3). The paper's sentence "tabu matches ML at 28 dB" must be removed.
16x16 QPSK true ML: 8 dB 2.52e-2, 10 dB 3.59e-3, 12 dB 3.20e-4, 14 dB 1.56e-5, 16 dB 0 (old values 4.2e-3 / 4.1e-4 at 10 / 12 dB were slightly high from capping). Tabu 2N stays ~1 to 1.5 dB from ML.

**K-best** (kbest.py; breadth-first, real model, SQRD; same channels). Cost = real multiplies per problem in the tree search (QR not counted; tabu's Gram matrix not counted either). Tabu M flips cost about 2MN operations (field update + scan): 16x16 QPSK 2N = 4.1k, 32x32 QPSK 2N = 16k.
| config | SNR | tabu 2N | K-best K=8 | K=16 | K=64 | ML |
| 16x16 QPSK (K=8: 4.4k mults) | 10 | 5.3e-3 | 8.8e-3 | 4.6e-3 | 3.8e-3 | 3.6e-3 |
| | 12 | 1.1e-3 | 1.0e-3 | 3.4e-4 | 3.2e-4 | 3.2e-4 |
| | 14 | 1.7e-4 | 3.1e-5 | 1.6e-5 | 1.6e-5 | 1.6e-5 |
| 32x32 QPSK (K=16: 34k mults) | 10 | 2.35e-3 | 3.2e-2 | 1.7e-2 | 4.0e-3 | 1.6e-3 |
| | 12 | 1.0e-4 | 6.3e-3 | 1.9e-3 | 1.4e-4 | 1.0e-4 |
| | 14 | 7.8e-6 | 4.8e-4 | 7.8e-6 | 7.8e-6 | 7.8e-6 |
| 16x16 16QAM (K=16: 9.9k mults) | 20 | 4.2e-2 | 4.0e-3 | 8.3e-4 | 3.1e-5 | 3.1e-5 |
| | 24 | 1.6e-2 | 4.1e-4 | 0 | 0 | 0 |
Verdict: at equal compute, K-best matches or beats tabu on 16x16 QPSK from 12 dB and wins by orders of magnitude on 16QAM; tabu wins on 32x32 QPSK at 10 to 12 dB (K-best needs K>=64, ~8x tabu's compute, to come close). Ising detectors are not a better software detector than K-best in general; the slot gap argument should be stated for K-best too.
