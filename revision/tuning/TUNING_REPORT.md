# Are the SA, SB and tabu settings in the SB edge paper well tuned?

Checked 2026-12-16 in the cloud (x86, 4 cores) with the paper's own solver code:
`heuristics.py` (numba SA and tabu, the reference that the C and GPU tabu match move for move) and
`journal_kit/sb_fast.py` (the paper's SB loop and ballistic SB). Graphs: new random dense 0/1 graphs
with edge probability 0.5 (same family as the Rudy benchmark graphs, not the same instances),
3 graphs each at 1000, 2000 and 4500 nodes, 2 seeds per setting. eta is measured against the best
cut found by any run here, mostly 32-agent ballistic SB at K = 1664. Quality only: no Jetson timing.

## Short answer

| Solver | Paper setting | How it was chosen | Best setting found here | Does it change a paper number? |
|---|---|---|---|---|
| SB (constant pump) | alpha 0.3, beta 1.0, dt 0.4, K = 52 | 24 x 26 grid at six time steps (Sec. IV) | Paper point is best at 4500. At 1000/2000, dt 0.5 or alpha 0.5 with beta 1.4 gives about +0.015 eta at K = 52 | No. SB is, if anything, slightly under-tuned at small N, which works against SB |
| SA | T0 = 0.25 sqrt(N), T1 = 0.1 T0 | Tuned on one 1000-node graph | Paper schedule is best of 20 schedules at 64 and 256 sweeps at every size; within 0.008 at 16 sweeps | No |
| Tabu | tenure max(10, N/100) + random 0-9 | One rule, not tuned (paper says so) | N/20 (N/40 close) | Not at 0.5N moves (Tables XII, XIII). Yes for long runs: Table XI 3.2N row and Table XIV tabu TTS99 |

## Tabu: mean eta by tenure and move budget (6 runs per cell)

| N | config | 0.5N | 0.8N | 1N | 3.2N | 16N | 32N |
|---|---|---|---|---|---|---|---|
| 1000 | N/10 | 0.908 | 0.943 | 0.950 | 0.977 | 0.986 | 0.988 |
| 1000 | N/20 | 0.909 | 0.947 | 0.955 | 0.986 | 0.993 | 0.995 |
| 1000 | N/40 | 0.909 | 0.943 | 0.954 | 0.983 | 0.991 | 0.995 |
| 1000 | N/5 | 0.909 | 0.943 | 0.948 | 0.958 | 0.970 | 0.970 |
| 1000 | paper max(10,N/100) | 0.909 | 0.943 | 0.951 | 0.975 | 0.982 | 0.985 |
| 2000 | N/10 | 0.905 | 0.937 | 0.948 | 0.972 | 0.981 | 0.985 |
| 2000 | N/20 | 0.905 | 0.939 | 0.950 | 0.978 | 0.987 | 0.990 |
| 2000 | N/40 | 0.905 | 0.940 | 0.948 | 0.975 | 0.985 | 0.990 |
| 2000 | N/5 | 0.905 | 0.927 | 0.934 | 0.960 | 0.963 | 0.963 |
| 2000 | paper max(10,N/100) | 0.905 | 0.937 | 0.944 | 0.972 | 0.978 | 0.979 |
| 4500 | N/10 | 0.909 | 0.938 | 0.949 | 0.968 | 0.979 | 0.980 |
| 4500 | N/20 | 0.909 | 0.940 | 0.952 | 0.974 | 0.986 | 0.988 |
| 4500 | N/40 | 0.909 | 0.939 | 0.948 | 0.974 | 0.984 | 0.986 |
| 4500 | N/5 | 0.909 | 0.928 | 0.937 | 0.951 | 0.956 | 0.956 |
| 4500 | paper max(10,N/100) | 0.909 | 0.939 | 0.948 | 0.968 | 0.978 | 0.978 |

At 0.5N moves, the budget behind the latency and energy headline (Tables XII and XIII), every tenure gives the same eta (0.905 to 0.909): tenure does not bind in so few moves, so that comparison is fair.
From about 1N moves on, N/20 beats the paper's rule: +0.003 to +0.006 at 1N, +0.006 to +0.011 at 3.2N, +0.010 at 32N.

Runs (of 6) that reach eta >= 0.99:

| N | config | 4N | 8N | 16N | 32N |
|---|---|---|---|---|---|
| 1000 | N/10 | 0 | 0 | 0 | 1 |
| 1000 | N/20 | 2 | 4 | 5 | 6 |
| 1000 | N/40 | 2 | 2 | 4 | 5 |
| 1000 | N/5 | 0 | 0 | 0 | 0 |
| 1000 | paper max(10,N/100) | 0 | 0 | 0 | 0 |
| 2000 | N/10 | 0 | 0 | 0 | 1 |
| 2000 | N/20 | 0 | 0 | 2 | 4 |
| 2000 | N/40 | 0 | 0 | 2 | 4 |
| 2000 | N/5 | 0 | 0 | 0 | 0 |
| 2000 | paper max(10,N/100) | 0 | 0 | 0 | 1 |
| 4500 | N/10 | 0 | 0 | 0 | 0 |
| 4500 | N/20 | 0 | 0 | 1 | 1 |
| 4500 | N/40 | 0 | 0 | 1 | 1 |
| 4500 | N/5 | 0 | 0 | 0 | 0 |
| 4500 | paper max(10,N/100) | 0 | 0 | 0 | 0 |

With the paper's tenure, tabu almost never reaches 0.99; with N/20 it does at 1000 (5 of 6 by 16N) and sometimes at 2000 and 4500.
So the 1-core tabu column of Table XIV (533 / 5,626 / 471,855 ms at eta >= 0.99) is far too slow.
Rough estimate from these hit rates and the paper's own per-move Jetson times: about 70 to 90 ms at 1000,
about 1 s at 2000 and about 15 s at 4500 with tenure N/20 (6 runs per cell, so order-of-magnitude only).
That is still slower than SB (13 / 52 / 586 ms), so the conclusion holds, but the ratios shrink.
GPU tabu in Table XIV also used the short tenure and would improve too. The sentence "7.6 to 24 times faster than any alternative"
is the number most at risk: at 1000 nodes a re-tuned tabu could bring it below 7.6x.

## SA: paper schedule against 20 schedules (T0 x 0.25-4, T1/T0 0.01-0.3)

Mean eta, paper schedule vs best schedule:
- N = 1000: 16 sweeps 0.917 vs 0.925; 64 sweeps 0.969 vs 0.969; 256 sweeps 0.990 vs 0.990
- N = 2000: 16 sweeps 0.919 vs 0.919; 64 sweeps 0.959 vs 0.959; 256 sweeps 0.980 vs 0.980
- N = 4500: 16 sweeps 0.909 vs 0.910; 64 sweeps 0.957 vs 0.957; 256 sweeps 0.981 vs 0.981

Lower starting temperatures (0.5x and below) are worse here at every budget. The paper says SA in Table XIV used a starting
temperature "re-tuned for long runs" (0.5x a scale estimate, run 5a). That code is only on the Jetson (~/edge_kit/run5),
so I could not check that it is the same scale; if it means 0.5 x 0.25 sqrt(N), it is weaker than the original schedule here.

## SB constant pump: paper point vs a 3 x 4 x 3 grid (dt 0.3-0.5, alpha 0.1-0.5, beta 0.7-1.4)

- N = 1000, K = 52: paper 0.904 (1 agent), best 0.920 at dt 0.5, alpha 0.3, beta 1.0
- N = 1000, K = 128: paper 0.950 (1 agent), best 0.957 at dt 0.4, alpha 0.5, beta 1.4
- N = 2000, K = 52: paper 0.898 (1 agent), best 0.913 at dt 0.4, alpha 0.5, beta 1.4
- N = 2000, K = 128: paper 0.946 (1 agent), best 0.952 at dt 0.4, alpha 0.5, beta 1.4
- N = 4500, K = 52: paper 0.896 (1 agent), best 0.896 at dt 0.4, alpha 0.3, beta 1.0
- N = 4500, K = 128: paper 0.944 (1 agent), best 0.944 at dt 0.4, alpha 0.3, beta 1.0

One SB setting is used at every size, picked so that it is stable at the largest graph (dt 0.5 is past the stability edge at 4500).
Tuning per size would make SB reach eta 0.90 in fewer than 52 iterations at 1000 to 2000 nodes, which would favour SB, not hurt it.

## Was the tuning effort comparable?

No, on paper: SB got a large grid sweep and a stability rule, SA one tuning graph, tabu none. In effect it matters less than that suggests:
SA's schedule happens to be near-optimal, and tabu's untuned tenure only costs quality in long runs. The fair fix is to state the tenure
sweep and use N/20 (or re-run with it) wherever tabu runs longer than about 1N moves: Table XI's 3.2N row, Table XIV, and the
"Baseline tuning" paragraph.

## Not checked
- The MIMO tabu and SB detector settings (Section X).
- Jetson timing: all numbers here are quality per unit of work; times are inferred from the paper's own Jetson measurements.

## Files
- `sweep_tabu_sa.csv`, `sweep_sb.csv`, `ref_bsb.csv`: every run (cut values; eta = (cut - W/2) / (best - W/2)).
- `scripts/`: the three sweep scripts (they import the paper's own solver code from the private repo).

## Jetson rerun of Table XIV with tenure N/20 (2026-12-16, 09:07-09:35 Jetson time)

Kit: ~/edge_kit/run5_tenure_n20 (copy of run 5a bench5.py, only the tenure and longer budgets changed). Clocks locked at 1020 MHz, oc3 flat (20 -> 20).
Results: sweep_out/edge/run5_tenure_n20/summary_v2.txt and summary_v2_fold.txt, archive run5_tenure_n20_results_v2.tgz (sha256 4218a21e3d46bbd289f15b821f0ded8c0fae726e14246b37fd912627cdb7e0f6).
Control: old tenure at 1N/2.4N reproduces run 5a cuts exactly, and times agree within 0.4%.

TTS99 in ms vs the run 5a best-known cuts, fastest budget. Paper value -> tenure N/20. SB column is the paper's.

| Target | N | GPU SB (paper) | GPU tabu 16 | 1-core tabu |
|---|---|---|---|---|
| eta >= 0.95 | 4500 | 153 | 139 -> 140 | 61 -> 62 |
| eta >= 0.99 | 1000 | 13 | 99 -> 17.1 | 533 -> 114 |
| eta >= 0.99 | 2000 | 52 | 1,122 -> 158 | 5,626 -> 570 |
| eta >= 0.99 | 4500 | 586 | 121,644 -> 1,641 | 471,855 -> 6,793 |
| eta >= 0.995 | 4500 | 586 | not reached -> 27,591 | not reached -> 83,230 |

What changes in the paper:
- "7.6 to 24 times faster than any alternative" at eta >= 0.99 becomes about 1.3x (1000), 3.0x (2000) and 2.8x (4500); the fastest alternative is now GPU tabu at every size.
- "At eta >= 0.995 on 4500 nodes it is the only method that reached the target" is no longer true: tabu reaches it, about 47x slower than SB.
- SB is still the fastest method at eta >= 0.99 and 0.995. The eta >= 0.95 row does not change.
- At 1000 nodes, tenure N/20 tabu found cuts above the best-known on 2 of 5 graphs (+2 and +6). Folding these in gives GPU tabu 17.1 / 57.1 ms (0.99 / 0.995) and 1-core 121 / 302 ms. The SB value at 1000 would need recomputing against the new reference (likely a very small change).
- TTS99 values above about 10,000 ms rest on few successes.
