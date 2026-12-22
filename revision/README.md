# Revised study: tabu search, SA and SB on a Jetson Orin Nano

Code and data for:

> T. D. Tanaka, T. Sinn and S. Moazeni, "The Limits of Edge Software for MAXCUT and QUBO:
> Tabu Search, Simulated Annealing and Simulated Bifurcation on a Jetson Orin Nano," submitted, 2027.

Everything for this paper is under `revision/`, except the SB library itself (`../src/`), the
instance recipe (`../graph_generation/`) and the earlier measurements that the paper's appendices
reuse (`../results/`, `../verify/`). The top-level files of this repository belong to the earlier
version of the study and are unchanged.

Figure and table numbers differ between the full paper and its short version with supplement, so
the map below names each item by its caption.

## Layout

    analysis/          PyTorch SB analysis run on a CPU: eta ladder, quality by data type, INT8 diagnosis,
                       best-of-B, x86 baselines (analysis/baselines), instance families (analysis/generality),
                       parameter maps on eta (analysis/phase_eta), plotting scripts, result CSVs
    jetson_pytorch/    PyTorch SB on the Jetson: time to eta 0.90, tail latency, SA/tabu reference on the Arm core,
                       power modes, INT8 variants (int8_rn.py), and the raw CSVs of those runs
    edge-solver/       optimized solvers and Jetson campaigns:
                         kit/, run1/, run2/   C tabu (one Arm core) and CUDA batched tabu, checked move for move
                         run3/, run4/         equal-quality latency/energy, high-quality ballistic SB vs tabu
                         run5/                fused single-kernel SB (sb_fused.cu), time to 99% success, 60-node task
                         run6_sa/             C and CUDA simulated annealing, re-fold of best-known cuts (refold.py)
                         run6_quiet/          quiet-board re-timing of the GPU tabu and fused SB results
                         run7_n60/            SA and tabu on the 60-node task
                         run8_k2000/          K2000 (2000-spin complete +-1 graph): SB, SA, tabu, energy
                         run9_sbmean/         SB with the mean edge weight removed; run9b_tts.sh repeats its high-quality section
                         mimo_kit/, ber/, kbest_kit/   MIMO detection: tabu kernel, BER vs SNR, ML, K-best
                         families_tabu/       tabu on the other instance families
                         jetson_results/      per-run summaries (RUN1..RUN5_SUMMARY.md, cpu1.csv, cpu6.csv)
    journal_kit/       SB iteration budget, ballistic vs constant-coefficient SB, CUDA-graph timing, ensembles
    mimo/              SB as a MIMO detector: fused kernel (sb_mimo.cu), slot throughput, BER
    verification/      independent checks: exact optima on small graphs, reference cuts, 60-node ground states,
                       SB/tabu kernels against references; Lean proofs of the cut identity, the flip gain
                       and the INT8 shift error bounds (lean/)
    density_check/     quality of each solver versus edge density, and the coupling structure of MIMO problems
    tuning/            parameter sweeps checking the SB, SA and tabu settings (quality only, x86)
    raw/               per-run raw archives from the Jetson (19 files, 15 MB); RAW_DATA.md lists them with checksums

## Where each result comes from

| Paper item (caption) | Code | Data |
|---|---|---|
| eta versus iteration budget (figure) | `analysis/eta_ladder.py`, `analysis/fig_eta.py` | `analysis/results/eta_ladder_fp32.csv`, `iters_to_eta.csv` |
| Time to quality on one x86 CPU core (table) | `analysis/baselines/run_baselines.py`, `tune_sa.py` | `analysis/results/baselines_1000.csv`, `baselines_2000.csv` |
| Optimized tabu search on the Jetson, time and energy per solve (table) | `edge-solver/kit/` (`tabu_c.c`, `tabu_gpu.cu`), `edge-solver/run3/` (`power.py`) | `edge-solver/jetson_results/RUN1..RUN3_SUMMARY.md`, `cpu1.csv`, `cpu6.csv`; raw: RAW_DATA.md |
| Time to eta = 0.90, CUDA graph / eager / CPU (table and figure) | `jetson_pytorch/jetson_tts_eta.py`, `journal_kit/jetson_graph_tts.py`, `analysis/fig_tts_measured.py` | `analysis/results/jetson/final_tts_eta.csv`, `tts_cpu_fp32_summary.csv`, `tts_measured_table.csv` |
| Latency over 1000 consecutive solves (table) | `jetson_pytorch/jetson_tail_latency.py`, `jetson_tail_fast.py` | `analysis/results/jetson/final_tail.csv` |
| eta by data type, including the three INT8 variants (table) | `analysis/quality_dtype.py`, `analysis/int8_patch.py`, `analysis/int8_diag.py`; INT8 variants at run time: `jetson_pytorch/int8_rn.py` | `analysis/results/quality_dtype_*.csv`, `int8_diag.csv`, `summaries/` |
| SB on the Jetson GPU: baseline CUDA graph, baseline fused kernel, mean-removed fused kernel (table) | `edge-solver/run9_sbmean/` (`sb_fused.cu`, `bench9.py`, `ana9.py`); baseline also `edge-solver/run5/` | `edge-solver/run9_sbmean/results/run9_fused_k20.csv`; `edge-solver/jetson_results/RUN5_SUMMARY.md` |
| Time per solve at eta about 0.91 (figure) | `analysis/fig_edge.py` | run 3, run 5c, run 6 and run 9 results (paths in the script's docstring) |
| Time per solve by solver and processor (table) | assembled from the tables above | as above |
| Simulated annealing on the Jetson (section, SA rows) | `edge-solver/run6_sa/` (`sa6_c.c`, `sa_gpu.cu`, `bench_sa.py`, `ana_sa.py`) | `edge-solver/run6_sa/results/run6_sa_summary.txt` |
| Time to 95/99/99.5% success against best-known cuts (table) | tabu, SA: `edge-solver/run5/bench5.py`, `edge-solver/run6_sa/refold.py`; SB: `edge-solver/run9_sbmean/run9b_tts.sh`, `bench9.py tts` | `edge-solver/run6_sa/results/refold_summary.md`, `edge-solver/run9_sbmean/results/run9b_tts99_new_sb.csv` |
| K2000: time to a cut of 33,000 with 99% probability, published systems vs the Jetson (table) | `edge-solver/run8_k2000/` (`bench_k2000.py`, `ana_k2000.py`) | `edge-solver/run8_k2000/results/run8_k2000_summary.md`; published values cited in the paper |
| Industry targets (table; MIMO, 60-node and K2000 rows) and one 5G NR slot (table) | `mimo/`, `edge-solver/mimo_kit/`, `edge-solver/kbest_kit/`, `edge-solver/ber/`, `edge-solver/run8_k2000/` | `mimo/JETSON_RESULTS.md`, `edge-solver/ber/BER_SUMMARY.md` and CSVs, `edge-solver/run6_sa/results/kbest_summary.md`, `run8_k2000_summary.md` |
| 60-node task against the CIM chip (text and targets table) | `edge-solver/run5/t60.c`, `edge-solver/run7_n60/` | `RUN5_SUMMARY.md`, `edge-solver/run6_sa/results/run7_n60_summary.md`, `verification/n60.npz` |
| Edge density and MIMO coupling structure (text, Problem Instances) | `density_check/scripts/` | `density_check/*.csv`, `density_check/README.md` (cloud CPU, quality only) |
| Hardware for one MIMO carrier (table) | first-principles estimate in the paper; no measured data | |
| SB parameter maps, reliable share, beta band, operating window (appendix figures and table) | `../phase_sweep_all.py`, then `analysis/phase_eta/phase_eta.py` | `../results/phase_all/`, `analysis/phase_eta/recparams_eta.csv` |
| Per-iteration compute time by data type (appendix figure) | `../results/benchmark_results/sync_fix/cpu_periter.py`, `locked_periter.py` | `../results/benchmark_results/sync_fix/` |
| Batch scaling and free batch (appendix figure and table) | `../results/benchmark_results/sync_fix/batch_scaling_v4.py` | `../results/benchmark_results/sync_fix/batch_scaling_v4.csv` |
| Matrix-multiply kernel metrics (two appendix tables) | `../sb_profile_run.py` | `../verify/ncu_summary.csv`, `../verify/ncu_batch50.csv` |
| Best-of-B eta versus ensemble size (appendix table) | `analysis/agents_quality.py` | `analysis/results/agents_quality.csv` |
| Graph-mode solve time versus ensemble size (appendix table) | `journal_kit/jetson_graph_tts.py`, `jetson_followup.py` | `journal_kit/FINDINGS.md` |
| Other instance families (appendix table) | `analysis/generality/generality.py`, `edge-solver/families_tabu/` | `analysis/generality/generality.csv`, `edge-solver/families_tabu/fam_tabu.csv` |

## Platform and conventions

NVIDIA Jetson Orin Nano 8 GB, JetPack 6.2.1 (L4T 36.4.7), CUDA 12.6, PyTorch 2.5.0a0 (NVIDIA build),
MAXN SUPER, clocks pinned with `jetson_clocks` (GPU 1020 MHz, CPU 1.728 GHz). Each run summary states
whether the desktop was stopped and the over-current counter at start and end.

Quality is the normalized excess cut, eta = (C - W/2) / (C_ref - W/2), where W is the total edge weight
and C_ref the best-known cut. Best-known cuts are the best found by any method in any run
(`edge-solver/run6_sa/refold.py`).

K2000 is `benchmarks/maxcut/WK2000_1.rud` from the public code of the Free-Energy Machine paper
(github.com/Fanerst/FEM, Shen et al., Nature Computational Science 2025); it is not redistributed here.
Place it as `edge-solver/run8_k2000/K2000.txt`; `bench_k2000.py check` validates it (2000 nodes,
1,999,000 edges of weight +-1, total weight -1040) before any timing.

Instances are Rudy random graphs, 50% density, seeds 6000 and up; `../graph_generation/README.md`
regenerates them exactly. Set `SB_REPO` to this repository's root, `GDIR` to the graph folder and `RUDY`
to the rudy binary; scripts default to `SB_REPO/graphs` and `rudy` on the path.

The shipped INT8 path in `../src/` floors its arithmetic shifts ("INT8, floor shift" in the paper).
`jetson_pytorch/int8_rn.py` switches it at run time to round-to-nearest shifts (dtype `int8_rn`) and,
with `exact_dt=True`, to 12-bit dt and dt*alpha constants (dtype `int8_dt`). The library itself is
unchanged, so the earlier version's results still reproduce.

Kit folders are copies of what ran on the board, so shared files (`common.py`, `tabu_c.c`, ...) repeat
across runs on purpose. `jetson_pytorch/results/jetson_2026-12-14/scripts/` holds the exact scripts of
that run and `scripts_original/` the versions before the changes listed in its README.
