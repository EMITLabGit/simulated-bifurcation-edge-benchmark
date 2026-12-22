# Journal-push experiments: findings and paper change plan (2026-12-15)

Board: Jetson Orin Nano 8 GB (the Jetson), MAXN_SUPER, GPU pinned 1020 MHz, L4T R36.4.7, torch 2.5.0a nv24.08.
Raw data (on the Jetson): `~/simulated-bifurcation-edge-benchmark/sweep_out/journal/`
- `journal_results.tgz` (main run; sha256 35a458f0…a8f903). Timings in this run were 10–60% slow: oc3 over-current events at N>=1500 and a slower board state. Use for eta, batching, CPU parallel; NOT for headline GPU times.
- `journal_results_bsb.tgz` (bSB vs cc ladder; sha256 2c769ebd…41586b)
- `journal_results_followup.tgz` (bSB tuning sweep, single-session re-time, high-budget tabu; sha256 a6251de4…07d89d0). 0 oc3 events, 3 passes within 1%. Headline numbers come from here.
CPU sweeps (cloud x86, FP32): `variants_*.csv`, `fine_*.csv` (copy kept below in this folder if needed; regenerate with `variants_cpu.py`).

Kit fix: `sb_fast.py` FP32 aliasing bug (A_in.float() returned the same tensor) found in the Jetson smoke test, fixed before the full run (`kit_fix1`), mirrored here.

## 1. Headline GPU time to eta 0.90 (CUDA graph, whole solve one launch, K=52, median ms, single session)

| N | 100 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16, 1 agent | 1.18 | 1.17 | 2.62 | 5.68 | 8.49 | 13.81 | 17.00 | 25.71 | 25.16 | 40.72 |
| FP16, 32 agents | 0.82 | 1.39 | 3.01 | 7.16 | 8.48 | 16.13 | 17.70 | 28.45 | 27.81 | 45.31 |
| FP32, 1 agent | 0.74 | 1.58 | 4.25 | 7.88 | 12.35 | 19.78 | 28.60 | 37.23 | 44.05 | 57.55 |

eta 0.897–0.907 at N>=500 (0.92–0.93 at 100). p99 within 1–3% of median at N>=1500. 3500 slower than 4000 reproduces with no throttling: GEMM shape effect.
Paper's current Table III (PyTorch eager, 18–47 ms) is launch-overhead bound: graph speedup ~15x at 100, ~6x at 1000, ~1x at >=3000 (bandwidth bound).
Graph mode removes idle gaps and in the main run tripped oc3 at N>=1500 (power-rail limit, not clocks). Report as an edge finding.

## 2. Constant pump (paper, "cc") vs Goto bSB vs dSB

- Paper's loop = bSB update (positions in coupling, inelastic walls) with Alana's constant pump alpha instead of the ramp.
- Same cost per iteration (Jetson: within 1% at equal K). Wall time = f(K).
- Iterations to target (CPU, 10/7 graphs; Jetson agrees): eta 0.90: cc 52 vs bSB 58–80 (grows with N). eta 0.95: cc ~155 vs bSB ~105. cc saturates at 0.96–0.97; bSB reaches 0.98–0.99 by K=256.
- Jetson FP16 1 agent: to 0.90 cc is 1.15–1.4x faster (2.9 vs 3.4 ms at 1000; 8.5 vs 11.9 at 2000; 41 vs 58 at 4500).
- Tuned bSB (dt 0.6–0.97 of window limit x ramp 0.25–1.0 of K) at K=52: best 0.898 vs cc 0.900 at N=1000; 0.856 vs 0.906 at N=4000. cc advantage survives tuning and grows with N.
- Goto default dt=1.25 diverges on dense 0/1 graphs (all spins one side, eta -20). Window rule dt < 2/sqrt(1+c0|lam_min|) = 2/sqrt(1+0.5 sqrt(dbar)) predicts the edge: N=1000 limit 0.573 (0.5 ok, 0.6 fails); N=2000 limit 0.488 (0.45 ok, 0.5 fails). Strong new support for the window contribution.
- dSB fails on dense 0/1 graphs at every dt tried (0.005–1.25): uniform Perron mode with sign feedback. Report as a limitation of dSB on nonnegative dense couplings (Goto's results use zero-mean +-1).

## 3. GPU SB vs tabu on the same board (single-session times)

Tabu, one pinned Arm core (eta / ms):
| N | 0.5N moves | 1.0N | 2.4N | 6.4N |
|---|---|---|---|---|
| 1000 | 0.905 / 3.18 | 0.950 / 4.58 | 0.964 / 8.40 | 0.972 / 19.0 |
| 2000 | 0.909 / 12.4 | 0.949 / 18.2 | 0.972 / 33.7 | 0.981 / 76.7 |
| 3000 | 0.916 / 27.1 | 0.957 / 42.2 | 0.975 / 79.9 | 0.985 / 186.5 |
| 4500 | 0.915 / 65.6 | 0.957 / 94.9 | 0.972 / 181.5 | 0.982 / 424.4 |

- eta 0.90, latency: GPU SB (cc FP16) beats one core 1.2x (1000), 1.46x (2000), 1.6x (3000), 1.6x (4500).
- eta 0.95: roughly even (bSB K=104–128 vs tabu 1.0N): 5.0 vs 4.6 ms at 1000; 86.7 vs 94.9 ms at 4500.
- eta 0.97–0.98: bSB ahead ~2–2.4x (1000: 0.982 in 9.0 ms vs tabu 0.972 in 19 ms; 4500: 0.974 in 135 ms vs tabu 0.972 in 182 ms, 0.978 in ~327 ms).
- Throughput: 6 pinned tabu processes give 3.4–3.9x over one core (1.18 / 4.16 / 8.94 / 20.2 ms per solve at 1000/2000/3000/4500, main run). GPU SB loses ~2x at 4500. Batching P problems per launch: 1.73 ms/problem at 1000 (P=8), ~40 ms at 4500 (P=2; P>=4 OOM). Loss holds at every size.
- Mechanism: CPU and GPU share 102 GB/s LPDDR5. SB streams the full matrix K times (K=52: ~2 GB at 4500 FP16, >=20 ms floor), tabu touches ~0.5 N rows. On a unified-memory SoC the GPU cannot win throughput at matched quality; SB wins single-solve latency because the GPU streams faster than one core.

## 4. Literature (cite; trim novelty claims)
- Lower window edge (bifurcation at lam_max) already appears for CIM: Nat. Commun. 14 (2023), "Bifurcation behaviors shape how continuous physical dynamics solves discrete Ising optimization". Claim novelty only for the stability edge, its Perron/mean-degree law, and the bSB/dSB divergence result.
- eta = MaxCut-gain ratio (Charikar & Wirth, FOCS 2004). Present eta as applying the gain normalization to benchmarking, not as a new metric.
- GPU SB prior art to cite: arXiv 2612.14745 (phase-leading SB, T4 GPU, Dec 2026); github simonews/sb-maxcut (course project, CUDA bSB/dSB).

## 5. Paper change plan
1. Replace Table III / Fig. 6 GPU numbers with the CUDA-graph re-time (keep eager as "framework overhead" column); restate CPU/GPU crossover (CPU FP32 5.4 ms at 100 vs GPU 0.7–1.2 ms: GPU now faster at every size).
2. New section: constant pump vs bSB vs dSB (iterations-to-eta table, tuning sweep, divergence at Goto default dt predicted by the window).
3. Rewrite Sec. IX: latency at eta 0.90/0.95/0.97 vs one core, throughput vs six cores, bandwidth explanation.
4. Over-current finding for graph mode; run-to-run variability and how headline numbers were taken (single session, 3 passes, oc3=0).
5. Abstract/intro/conclusion: drop "tabu faster below 2500 nodes"; new guidance: cc for budgets <=~80 iterations, bSB above eta 0.95; GPU for latency, CPU cores for throughput.
6. Novelty wording per Sec. 4; fix data-availability sentence (post kit + CSVs or narrow the claim).
7. MIMO: keep as limitation, now with the fused-kernel numbers from the MIMO kit (sub-ms is reachable; throughput is the bar).
