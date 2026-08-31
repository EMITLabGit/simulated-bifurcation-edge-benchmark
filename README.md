# Benchmarking GPU-Accelerated Simulated Bifurcation for MAXCUT and QUBO at the Edge

Code and measurement data for:

> T. D. Tanaka, T. Sinn and S. Moazeni, "Benchmarking GPU-Accelerated Simulated
> Bifurcation for MAXCUT and QUBO at the Edge," submitted to *IEEE Transactions
> on Emerging Topics in Computing*, 2026.

This repository contains the modified Simulated Bifurcation solver used in the
paper, the benchmark drivers, the plotting scripts, and the raw result files
behind every figure and table. It does **not** contain the problem instances;
see [`graph_generation/README.md`](graph_generation/README.md) for the generator
and seed list that reproduce them exactly.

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

## Reproducing each figure and table

Run everything from the repository root. The instances must be generated first.

| Paper item | Produced by |
|---|---|
| Fig. 1 (α–β parameter maps), Fig. 2 (reliable grid share), Fig. 3 (β band scaling), Table I (per-size operating points) | `phase_sweep_all.py` |
| Fig. 4 (convergence curves), Fig. 5 (iterations vs. size) | `convergence_curves.py` |
| Fig. 6 (per-iteration compute time) | `run_test.py` → `plot_per_iteration.py` |
| Fig. 7, Fig. 8 (time to solution, CPU vs. GPU) | `plot_total_series.py` |
| Fig. 9 (batch scaling), Table II (free batch) | `sb_profile_run.py` |
| Tables III–IV (Nsight Compute kernel metrics) | `sb_profile_run.py` |
| Best-found reference cuts | `agent_sweep_gt.py` |

Usage for each script is in its module docstring.

### How the time-to-solution figures are computed

Figures 7 and 8 are **not** a single wall-clock measurement of a run-until-
converged loop. As stated in the paper, time to solution is the product of two
separately measured quantities:

    total_ms(seed) = per_iteration_time(seed, device, dtype) × iterations(size)

`plot_total_series.py` forms this product. The per-iteration times come from
`results/benchmark_results/fixed_iterations/` (fixed 1000-step runs, one agent);
the iteration counts come from the convergence study at the operating point
α = 0.3, β = 1.0, Δt = 0.4:

| N | 100 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 |
|---|---|---|---|---|---|---|---|---|---|---|
| iterations | 82 | 22 | 16 | 12 | 10 | 8 | 7 | 6 | 5 | 5 |

This is valid because the per-iteration time is parameter-independent: it
depends on the graph size, device and data type, not on α, β or Δt.

`bench_to_convergence.py` performs the direct end-to-end measurement instead.
Its output in `results/benchmark_results/to_convergence/` was recorded before
the coupling-parameter correction and therefore uses a superseded operating
point. It is retained for transparency and is **not** used for any figure in the
paper. Re-run the script to regenerate it at the current operating point.

## Timing methodology

Every timing measurement is preceded by a discarded warm-up run of the same
configuration. The first run after process start is consistently and
substantially slower than subsequent identical runs, which we attribute to
one-time environment and library initialization (CUDA context creation, kernel
selection and autotuning, allocator warm-up) rather than to the solver.

Batch-scaling and Nsight Compute measurements are taken with GPU clocks pinned
by `jetson_clocks`; `sb_profile_run.py` refuses to run if the clocks are not
locked.

Injected noise (ζ) is disabled for all reported results. It was evaluated and
found to have no significant effect on solution quality at the sizes and
operating point tested.

## License

MIT. This repository includes a modified copy of the upstream Simulated
Bifurcation library; see `LICENSE` and `NOTICE` for attribution and a summary of
the modifications. `rudy` is not redistributed here.
