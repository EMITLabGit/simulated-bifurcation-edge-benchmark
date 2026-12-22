# Simulated Bifurcation, Tabu Search and SA on the Jetson Orin Nano: Code and Data

This repository holds the code and measurement data for two versions of one study.

**Current version** (everything in [`revision/`](revision/README.md)):

> T. D. Tanaka, T. Sinn and S. Moazeni, "The Limits of Edge Software for MAXCUT and QUBO: Tabu Search,
> Simulated Annealing and Simulated Bifurcation on a Jetson Orin Nano," submitted, 2027.

[`revision/README.md`](revision/README.md) maps every figure and table of that paper to the script and
data behind it. It reuses this repository's SB library (`src/`), instance recipe (`graph_generation/`),
parameter sweeps (`results/phase_all/`) and timing data (`results/benchmark_results/sync_fix/`, `verify/`).

**Earlier version** (the rest of this page and the top-level files):

> T. D. Tanaka, T. Sinn and S. Moazeni, "Benchmarking GPU-Accelerated Simulated Bifurcation for MAXCUT
> and QUBO at the Edge," 2026. Not published; superseded by the current version.

The figure and table numbers below refer to that earlier manuscript.

## Earlier version

This part of the repository contains the modified Simulated Bifurcation solver, the benchmark drivers,
the plotting scripts, and the raw result files behind every figure and table of the earlier manuscript.
It does **not** contain the problem instances; see [`graph_generation/README.md`](graph_generation/README.md)
for the generator and seed list that reproduce them exactly.

## Platform

All measurements were taken on a single NVIDIA Jetson Orin Nano 8 GB
(six-core Arm Cortex-A78AE CPU, integrated Ampere GPU, 1024 CUDA cores,
32 Tensor cores, unified memory), in MAXN SUPER power mode.

| Component | Version |
|---|---|
| JetPack | 6.2.1 |
| CUDA | 12.6 |
| PyTorch | 2.5.0a (NVIDIA aarch64 build) |

The PyTorch wheel is the NVIDIA-provided Jetson build; the stock PyPI wheel will
not work. Install notes, including cuSparseLT, are in `setup_notes.md`.

Python dependencies: `torch`, `numpy`, `pandas`, `scipy`, `matplotlib`,
`seaborn`, `tqdm`, `tabulate`. `jetson_benchmark_jtop_experimental.py`
additionally needs `jtop` (jetson-stats).

## Layout

    src/simulated_bifurcation/   modified SB library (see NOTICE for the diff vs upstream)
    tests/                       upstream test suite plus benchmarking helpers
    graph_generation/            how to regenerate the MAXCUT instances
    results/                     raw measurement data behind the paper's figures
    ConvergenceParameters/       per-size time steps and convergence step counts
    verify/                      independent cross-checks of claims in the paper
    revision/                    current version: optimized tabu, SA and SB solvers, Jetson runs, analysis

## Reproducing each figure and table

Run everything from the repository root (or set `SB_REPO` to it). The instances
must be generated first.

**Read [`results/README.md`](results/README.md) before using any data here.**
Three generations of timing data are kept, and only `results/benchmark_results/sync_fix/`
backs the numbers in the paper. The earlier `fixed_iterations/` and
`to_convergence/` directories are retained for transparency and are superseded.

| Paper item | Produced by |
|---|---|
| Fig. 1 (alpha-beta parameter maps), Fig. 2 (reliable grid share), Fig. 3 (beta band scaling), Table I (per-size operating points) | `phase_sweep_all.py` |
| Fig. 4 (convergence curves), Fig. 5 (iterations vs. size) | `convergence_curves.py` |
| Table II (solution quality by data type) | `sync_fix/conv_sweep.py` -> `sync_fix/conv_analyze.py` |
| Fig. 6 (per-iteration compute time) | `sync_fix/cpu_periter.py`, `sync_fix/locked_periter.py` -> `sync_fix/plot_cpu.py`, `sync_fix/plot_locked.py` |
| Fig. 7, Fig. 8 (time to solution, CPU vs. GPU) | `sync_fix/conv_sweep.py`, `sync_fix/cpu_conv_v2.py` -> `sync_fix/plot_locked.py`, `sync_fix/conv_analyze.py` |
| Fig. 9 (batch scaling), Table III (free batch) | `sync_fix/batch_scaling_v4.py` -> `sync_fix/plot_batch_scaling_v4.py` |
| Tables IV-V (Nsight Compute kernel metrics) | `sb_profile_run.py` -> `sync_fix/plot_ncu_utilization.py` |
| Best-found reference cuts | `agent_sweep_gt.py` |

(`sync_fix/` above is short for `results/benchmark_results/sync_fix/`.)

Usage for each script is in its module docstring.

### How the time-to-solution figures are measured

Figures 7 and 8 are direct end-to-end measurements, not a product of two other
quantities. Each graph is run for exactly the converged iteration count for its
size, at the operating point alpha = 0.3, beta = 1.0, dt = 0.4, and the
wall-clock time of that run is recorded in `sync_fix/conv_locked.csv` (GPU) and
`sync_fix/maxcut_cpu_conv.csv` (CPU), ten seed graphs per size:

| N | 100 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 |
|---|---|---|---|---|---|---|---|---|---|---|
| iterations | 82 | 22 | 16 | 12 | 10 | 8 | 7 | 6 | 5 | 5 |

Two older scripts in the repository root, `plot_per_iteration.py` and
`plot_total_series.py`, instead read the superseded `fixed_iterations/` data and
form the product `per_iteration_time x iterations`. They are kept as a record of
the earlier analysis and **do not reproduce the figures in the paper**. Likewise
`bench_to_convergence.py` writes into the superseded `to_convergence/`
directory.

### The integrator synchronization fix

Timing data recorded before 2026-07-04 is not comparable with what the paper
reports. The integrator forced a GPU-to-CPU synchronization on every step, so
per-iteration time measured serialized compute plus launch cost rather than a
pipelined stream. `results/benchmark_results/sync_fix/README.md` documents the
five causes, the fix, and a bit-identity check confirming the numerics are
unchanged: with fixed seeds the spins from the fixed code are identical to the
old code for every data type, on CPU and CUDA.

## Timing methodology

Every timing measurement is preceded by a discarded warm-up run of the same
configuration. The first run after process start is consistently and
substantially slower than subsequent identical runs, which we attribute to
one-time environment and library initialization (CUDA context creation, kernel
selection and autotuning, allocator warm-up) rather than to the solver.

All GPU timings reported in the paper are taken with the GPU clocks pinned by
`jetson_clocks`, so that measurements at different problem sizes are not
separated by frequency scaling; `sb_profile_run.py` refuses to run if the clocks
are not locked. The locked-clock and batch-scaling runs additionally require the
SoC over-current event counter to stay at zero for the whole run, recorded as the
`oc3` column in several CSVs, so that a throttling event invalidates the run
instead of silently biasing it.

Injected noise (ζ) is disabled for all reported results. It was evaluated and
found to have no significant effect on solution quality at the sizes and
operating point tested.

## License

MIT. This repository includes a modified copy of the upstream Simulated
Bifurcation library; see `LICENSE` and `NOTICE` for attribution and a summary of
the modifications. `rudy` is not redistributed here.
