# Measurement data

Three generations of timing data are kept here. **Only `sync_fix/` backs the
numbers reported in the paper.** The other two are retained for transparency and
are superseded; do not use them to check the manuscript.

| Directory | Status | What it is |
|---|---|---|
| `benchmark_results/sync_fix/` | **Current. Used by the paper.** | Measured after the integrator synchronization fix of 2026-07-04, with GPU clocks pinned by `jetson_clocks`. Ten seed graphs per size. |
| `benchmark_results/fixed_iterations/` | Superseded | Fixed 1000-step timing runs taken *before* the synchronization fix. Per-iteration times are inflated, in places by ~2x. The CPU files also hold only three seeds per size, not ten. |
| `benchmark_results/to_convergence/` | Superseded | End-to-end runs recorded 2026-05-05, before the coupling-parameter correction of 2026-06-30, so they use a different operating point. |
| `phase_all/` | Current | Parameter-sweep and convergence-curve data for Section IV. |
| `../ConvergenceParameters/` | Current | Per-size time steps and converged step counts. |

## Why there are three

The integrator forced a GPU-to-CPU synchronization on every step, which turned
per-iteration time into serialized compute plus launch cost rather than a
pipelined stream. `sync_fix/README.md` documents the five specific causes, the
fix, and the bit-identity check showing the numerics are unchanged. Everything
timed before that fix is therefore measuring the wrong thing, which is why it is
labelled superseded rather than deleted.

## What produced the paper's numbers

All of the following live in `benchmark_results/sync_fix/`. Run them from the
repository root, or set `SB_REPO` to the repository root.

| Paper item | Data file | Produced by | Plotted by |
|---|---|---|---|
| Fig. 6, CPU per-iteration time | `cpu_periter_after.csv` | `cpu_periter.py` | `plot_cpu.py` |
| Fig. 6, GPU per-iteration time | `periter_locked.csv` | `locked_periter.py` | `plot_locked.py` |
| Fig. 7, Fig. 8, time to solution (GPU) | `conv_locked.csv` | `conv_sweep.py`, `conv_gpu_v2.py` | `plot_locked.py`, `conv_analyze.py` |
| Fig. 7, Fig. 8, time to solution (CPU) | `maxcut_cpu_conv.csv`, `cpu_conv_v2.csv` | `cpu_conv_v2.py` | `plot_decomp.py` |
| Table II, solution quality by data type | `conv_locked.csv` cut column vs. `../../course_grain_ground_truths.csv` | `conv_sweep.py` | `conv_analyze.py` |
| MAXCUT vs. QUBO equivalence (Sec. IV) | `cpu_interleaved.csv`, `qubo_*_periter.csv`, `qubo_*_conv.csv` | `cpu_interleaved.py`, `conv_gpu_v2.py` | — |
| Table III, free batch | `batch_scaling_v4.csv` | `batch_scaling_v4.py` | `plot_batch_scaling_v4.py` |
| Fig. 9, batch scaling | `batch_scaling_v4.csv` | `batch_scaling_v4.py` | `plot_batch_scaling_v4.py` |
| Tables IV–V, kernel metrics | `../../verify/ncu_summary.csv`, `../../verify/ncu_batch50.csv` | `sb_profile_run.py` | `plot_ncu_utilization.py` |
| Sync-fix before/after evidence | `periter_before.csv`, `periter_after.csv`, `conv_before.csv`, `conv_after.csv` | `periter_sweep.py`, `conv_sweep.py` | `plot_compare.py`, `conv_analyze.py` |

`sync_fix/README.md` reports the same per-data-type accuracy figures that appear
as Table II of the paper, together with the bit-identity check for the
synchronization fix.

## Measurement protocol

The batch-scaling and locked-clock runs follow a fixed protocol: reboot, run
`jetson_clocks`, and require the SoC over-current event counter
(`soctherm_oc3_event_cnt`) to stay at zero for the duration, so that a throttling
event invalidates the run rather than silently biasing it. The `oc3` column in
several CSVs records that counter.
