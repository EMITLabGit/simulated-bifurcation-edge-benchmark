# Integrator sync fix — what changed and why

Date: 2026-07-04 · Branch: `worktree-int8-periter-overhead` · Device: Jetson Orin (CUDA)

## Problem

The GPU per-iteration compute time for **int8 had a different curve shape** than the float
dtypes in `phase_all/per_iteration/per_iter_gpu_*.png`: instead of a flat floor followed by a
gentle rise (fp16/fp32/fp64), int8 started ~2.3x above the floor, rose in an S-shape between
N=1500-3000, and plateaued at ~3x fp32. Since the int8 path's heavy compute is the same fp32
matmul (the int8 coupling matrix is upcast once at init — there is no int8 GEMM in use), the
per-iteration curve should have been a scaled/offset copy of the float curves. A different
*shape* meant implementation overhead, not compute.

## Root cause

The integration loop forced **GPU→CPU synchronizations every step**, so per-iteration time
degenerated into serialized GPU-compute + CPU-launch cost instead of a pipelined stream.
int8 suffered the most because its fixed-point path launches ~3x the kernels per step, and
its sync sat directly in the quadratic update:

| # | Location | Issue |
|---|----------|-------|
| 1 | `quadratic_momentum_update_q` | `float(self.quadratic_scale_parameter)` on a 0-dim CUDA tensor — a hard device sync **every step** (this alone was the S-shaped bulge: int8 2.37 → 0.91 ms/iter at N=2500) |
| 2 | `quadratic_momentum_update` (all float dtypes) | `alpha=self.time_step * self.quadratic_scale_parameter` passes a 0-dim device tensor; `addmm` converts it to a host Scalar — a sync every step (fp32 0.79 → 0.42 ms/iter) |
| 3 | `simulate_inelastic_walls[_q]` (all dtypes) | `momentum[mask] = 0` bool-index assignment goes through `nonzero()` — another per-step sync |
| 4 | int8 position/momentum updates | `.to(int32)`/`.to(int8)` chains allocated fresh tensors every step |
| 5 | `SimulatedBifurcationOptimizer.__init_quadratic_scale_parameter` | O(N²) sum computed inside the timed region whose result was never read |

## Changes (all in `src/simulated_bifurcation/optimizer/`)

`symplectic_integrator.py`
- Convert `quadratic_scale_parameter` to a host scalar **once in `__init__`**
  (`quadratic_scale_scalar`, `time_step_scale_scalar`); the alpha product is taken through the
  tensor op first so its rounding matches the old per-step value exactly.
- Walls use `masked_fill_` (no `nonzero()`, no sync; numerically identical).
- int8 updates reuse preallocated int32/int8 scratch buffers (`_scratch_i32`, `_scratch_i8`)
  instead of allocating via `.to()` chains; same widen-multiply-shift-narrow arithmetic.
- The exact power-of-two dequant (`/64`) / requant (`*64`) pair in the int8 quadratic update is
  folded out (bit-identical by linearity; powers of two are exact in fp32).
- The float copy of the int8 coupling matrix is built once in `__init__`.

`simulated_bifurcation_optimizer.py`
- Removed the dead `__init_quadratic_scale_parameter` (result never read; the integrator
  computes its own, including the adjacency coupling factor).

## Why it's safe

- **Bit-identity:** with fixed seeds, spins from the new code are 100% identical to the old
  code for fp32/fp16/int8, ballistic and discrete, on CPU and CUDA (g500, 80 steps, 8 agents).
  This is purely a scheduling/allocation fix; zero numerics change.
- **Accuracy at the paper operating point** (dt=0.4, α=0.3, β=1.0, agents=1, converged
  iteration counts, all 100 course-grain graphs, fixed code):

  | dtype | reference | mean acc | min acc | ≥98% of GT |
  |-------|-----------|----------|---------|------------|
  | fp16 | standard GT | 98.37% | 98.10% | 100/100 |
  | fp32 | standard GT | 98.36% | 98.07% | 100/100 |
  | fp64 | standard GT | 98.32% | 98.02% | 100/100 |
  | int8 | int8 GT | 102.09% | 100.24% | 100/100 |
  | int8 | standard GT | 98.25% | 97.85% | 93/100 |

  Mean accuracy before vs after the fix matches within run-to-run noise for every dtype
  (e.g. int8 102.08% → 102.09%), confirming behavior is unchanged.

## Measured impact (GPU, MaxCut, agents=1, same session/clock state)

Per-iteration (300 fixed steps, best of 2, ms/iter) — `per_iter_gpu_maxcut_syncfix.png`:

| N | int8 before | int8 after | fp32 before | fp32 after |
|---|---|---|---|---|
| 100 | 0.91 | 0.71 | 0.43 | 0.32 |
| 1500 | 1.46 | 0.73 | 0.55 | 0.34 |
| 3000 | 3.03 | 0.84 | 1.11 | 0.41 |
| 4500 | 3.16 | 0.98 | 1.38 | 0.66 |

int8 is now the same flat-then-rising shape as the float dtypes with a roughly constant
offset (its remaining extra fixed-point elementwise kernels), crossing below fp64 past
N≈2500. All float dtypes got ~1.4-2x faster as well (syncs 2 and 3 were in every path).

Time to convergence (converged iteration counts, mean over 10 graphs/size, ms) —
`time_to_convergence_syncfix.png`:

| N | int8 before | int8 after | fp32 before | fp32 after |
|---|---|---|---|---|
| 100 | 78.6 | 55.3 | 35.9 | 28.4 |
| 1000 | 20.1 | 14.2 | 9.2 | 7.8 |
| 3000 | 28.2 | 20.8 | 14.5 | 10.8 |
| 4500 | 46.6 | 36.3 | 31.5 | 24.5 |

~20-35% faster end-to-end for every dtype at every size.

## Files in this folder

- `per_iter_gpu_maxcut_syncfix.png`, `periter_before.csv`, `periter_after.csv`,
  `periter_sweep.py`, `plot_compare.py` — per-iteration before/after
- `time_to_convergence_syncfix.png`, `conv_before.csv`, `conv_after.csv`,
  `conv_sweep.py` / `conv_resume.py`, `conv_analyze.py` — to-convergence before/after +
  GT verification

## Follow-up 1: DVFS was shaping every GPU curve

After the sync fix the curves still flattened at large N. Sampling
`/sys/class/devfreq/17000000.gpu/cur_freq` during runs showed the cause: with the default
`nvhost_podgov` governor the GPU idles at **306 MHz** for small problems (the per-step
kernels are too small to trigger a ramp) and only approaches 1.02 GHz near N=4500. The
clock ramp cancels most of the N² work growth, producing the fake flattening. All GPU
benchmarking now requires `sudo jetson_clocks` first; the locked-clock CSVs here record the
sampled clock per run (`gpu_clock_mhz_min` = 1020 for every row).

## Follow-up 2: timer correction (commit "Synchronize CUDA before stopping...")

With the loop fully asynchronous, the internal timer in `Ising.minimize` stopped while
queued kernels were still executing — locked-clock fp32 read a flat 0.31 ms/iter through
N=4500, below the physical memory-bandwidth bound (~0.8 ms). The old code was implicitly
synced every step, so only post-fix measurements were affected. `torch.cuda.synchronize()`
is now called before `end_time`. The **locked-clock, synced-timer numbers below are the
authoritative ones**; the unlocked before/after tables above remain valid as relative
evidence (the "before" side was honest, the "after" side under-reported at large N).

## Authoritative results — GPU locked at 1.02 GHz, synced timer

Per-iteration (ms/iter, 300 fixed steps, best of 2) — `per_iter_gpu_locked.png`:

| N | fp16 | fp32 | fp64 | int8 |
|---|---|---|---|---|
| 100 | 0.34 | 0.33 | 0.33 | 0.75 |
| 1500 | 0.34 | 0.33 | 0.34 | 0.75 |
| 2500 | 0.34 | 0.36 | 0.75 | 0.76 |
| 3500 | 0.44 | 0.66 | 1.33 | 0.78 |
| 4500 | 0.69 | 1.00 | 2.10 | 1.07 |

Every curve is monotonic and physically interpretable: a kernel-dispatch floor
(~0.33 ms for floats, ~0.75 ms for int8's extra fixed-point kernels) followed by
memory-bandwidth-bound growth at a consistent ~76 GB/s effective for all dtypes
(fp64 leaves the floor first — largest bytes/element; fp16 last). int8 parallels fp32
with a constant offset (its matmul reads the same fp32 matrix) and crosses below fp64
from N≈2500.

Time to convergence (ms, converged iteration counts, mean of 10 graphs/size) —
`time_to_convergence_locked.png`:

| N | fp16 | fp32 | fp64 | int8 |
|---|---|---|---|---|
| 100 | 27.6 | 26.5 | 26.8 | 56.8 |
| 1500 | 6.2 | 5.7 | 6.9 | 11.1 |
| 3000 | 8.0 | 9.6 | 18.7 | 14.6 |
| 4500 | 16.2 | 23.3 | 53.0 | 30.5 |

Values from `conv_gpu_v2.csv` — the authoritative GPU convergence dataset: per-shape
warmup (no first-graph cuBLAS autotune spikes), maxcut/qubo interleaved per graph
(drift-proof domain pairs), OC counter stamped per row (static: throttle-free), one
session. It reproduces the original `conv_locked.csv` within noise except the fp16
tail, which the autotune spike had inflated ~19% (g4500: 19.2 -> 16.2 ms). Domain
deltas from the same-graph pairs: fp32/fp64/int8 +0.2-0.7% (equal); fp16 +17.9% at
g4000 and +10.4% at g4500 only (the tensor-core tiling effect, diluted by short runs),
zero elsewhere. Accuracy re-verified: maxcut 100/100 all dtypes; qubo floats 100/100,
int8 85/100 with the documented small-N pattern.

Accuracy verification on this run: fp32 100/100 and int8 100/100 (vs int8 reference)
within 2% of GT; fp16 99/100 (min 97.99%) and fp64 98/100 (min 98.00%) — random-init
jitter exactly at the threshold, consistent with all previous runs.

## CPU: the change barely moves it (measured to confirm)

The sync findings are GPU-scheduling-specific; on CPU everything was already synchronous.
Re-measured CPU per-iteration with clocks locked at 1.73 GHz (`jetson_clocks` pins CPU
too), before vs after (`per_iter_cpu_locked.png`, `cpu_periter_{before,after}.csv`):
after/before ratio mean 0.93 (up to 0.73 at N=100 where removing the dead O(N²) op and
the masked_fill walls matter relative to a tiny iteration; 0.96-0.98 at large N where the
matvec dominates). Curve shapes are unchanged: int8 tracks fp32 (its matmul is fp32
either way), fp64 ~2.3x fp32, fp16 slowest (no vectorized fp16 GEMM on aarch64). Note
the old committed CPU CSVs were measured with unlocked (DVFS) CPU clocks; these
locked-clock CSVs are the clean reference.

## QUBO domain (locked clock)

GPU QUBO sweeps (`qubo_gpu_periter.csv`, `qubo_gpu_conv.csv`,
`per_iter_gpu_domains_locked.png`, `time_to_convergence_domains.png`):

- **Per-iteration**: interleaved same-session A/B shows QUBO == MaxCut within a few
  percent for fp32/fp64/int8. The one real domain effect is **GPU fp16 at sizes where
  (N+1) breaks tensor-core tiling** (+37% at N=4000, reproduced at +31-47% by simply
  zero-padding the spin problem to N+1 — pure dimension, not domain). Larger
  cross-session differences in the sweep CSVs (up to +70% CPU fp32) turned out to be
  **measurement-session drift, not domain**: see the caveat below.
- **Convergence quality**: fp16/fp32/fp64 pass the 98% criterion 99-100/100 (mean 98.4%).
- **int8 QUBO small-N caveat**: int8 passes only 84/100 vs its int8 reference — the
  failures are entirely at N=100 (10/10, mean 94%) and N=500 (6/10); every instance at
  N>=1000 passes at ~99.6%. Cause: the binary-domain path quantizes the combined
  (J | -h) block matrix to int8 (~1/60 relative coupling precision), which small
  instances can't absorb. This is inherent to the int8 QUBO path (bit-identical before
  and after this branch), not a regression.
- QUBO binary-domain bit-identity old-vs-new code: 100% identical spins on CPU and CUDA
  for fp32/fp16/int8, including the int8 linear-term construction.

## Definitive CPU domain measurement (interleaved, OC-clean)

`cpu_interleaved.csv` / `per_iter_cpu_interleaved.png`: every (dtype, N) point measures
maxcut and QUBO back-to-back in the same process (drift-proof by construction), OC
counter verified static for the whole run. **CPU per-iteration time is domain-independent
for all four dtypes** — mean deltas fp16 -0.2%, fp32 +0.7%, fp64 +0.4%, int8 +1.9%.
Notably fp16 at N=4000 is +0.7% on CPU while the GPU pays +37% at the same size: the
tensor-core tiling penalty has no CPU counterpart. This supersedes the retracted
cross-session comparison (`qubo_cpu_periter.csv` vs `cpu_periter_after.csv`), which
remains in the folder for provenance only.

## Methodology caveat: cross-session drift (zram swap pressure)

Same code, locked clocks, cool temps — yet absolute timings drift up to **2x between
sessions** (e.g. CPU fp32 N=4500: 6.3 ms/iter in the Jul 6 sweep vs 12.6 two days later;
GPU fp32 1.00 vs 1.31). Two distinct mechanisms, both hwmon/measured:
1. **Over-current throttling under combined CPU+GPU load**: a 20 s simultaneous
   GPU-GEMM + CPU-matmul stress fires ~85 OC events/sec
   (`/sys/class/hwmon/hwmon2/oc3_event_cnt`) at ~26 W (5.2 A @ 5 V), while sysfs clocks
   still read 1020/1728 MHz — the throttle acts below the DVFS readout. Any session
   with concurrent GPU+CPU work (profiling alongside benchmarks, parallel jobs) is
   throttled and its numbers are suspect.
2. **Sequential single-device runs stay under the OC limit** (2 events in 6 days of
   sweeps) yet still drifted ~2x across sessions — accumulated zram swap /
   long-uptime memory state is the standing suspect for that component.
Consequences:
- **Never compare timings across sessions.** Any A/B (domains, dtypes, code versions)
  must be interleaved within one session/process. The per-domain sweep CSVs here were
  measured in separate sessions, so their absolute levels are not mutually comparable —
  the within-sweep curve *shapes* are fine.
- Before a benchmarking session: reboot, `jetson_clocks`, record
  `oc*_event_cnt` from `/sys/class/hwmon/hwmon2/` — and read it again after the run;
  a changed counter means the session throttled and absolute numbers are suspect.
  Verify with a known-baseline point. For publication absolutes, use a power supply /
  nvpmodel combination that sustains the load without OC events.
- This same effect (plus unlocked clocks) is why the pre-existing
  `fixed_iterations/course_iter_cpu_*` files show physically impossible
  domain differences (fp64 QUBO "faster" than MaxCut by 2.4x).

## NCU kernel profiles (locked clock, --clock-control none)

`sb_profile/*_{fp16,int8}.txt` (2026-07-06, SM frequency 1.01 GHz in-profile) confirm the
timing analysis at the kernel level:

- **fp16, N=4000, agents=1**: tensor-core `s16816gemm` dominates at 348 us/step,
  **86% memory throughput** (32 MB matrix → ~92 GB/s). The matmul is bandwidth-bound.
- **int8, N=3000, agents=1**: the dominant kernel is a **fp32 cublas gemv** (478 us/step,
  76% memory throughput) — no int8 GEMM kernel exists anywhere in the profile; the int8
  path pays full fp32 bytes on the dominant kernel. fp16's matvec is ~2x faster than the
  int8 path's, exactly the 2-byte vs 4-byte ratio.
- **Batching amortizes the matrix read**: at agents=50 the GEMM costs ~11 us/agent/step
  (fp16, N=4000) and ~20 us/agent/step (int8-path fp32, N=3000) vs 348/478 us at
  agents=1 — ~24-32x throughput gain per solve, while single-solve latency barely moves.
- **Small N confirms the dispatch floor**: at N=1000/agents=1 the fp16 GEMM takes only
  37 us/step against a 0.33 ms/iter wall floor — the GPU is mostly idle between kernel
  launches, so small-problem latency is dispatch-bound, not compute-bound.

(.ncu-rep files are kept untracked: 100+ MB, over GitHub's file limit. Filenames now
carry the dtype; the first int8 run overwrote the fp16 _a1/_a50 reports before this.)

## Complete device x domain matrix (locked clocks, fixed code, synced timer)

All four combinations measured at the paper protocol; verification = within 2% of
reference on 100 course-grain graphs (int8 vs its int8 reference):

| device x domain | per-iteration data | convergence verification | notes |
|---|---|---|---|
| GPU MaxCut | `periter_locked.csv` | fp32 100/100, fp16 99/100, fp64 98/100, int8 100/100 | authoritative baseline |
| GPU QUBO | `qubo_gpu_periter.csv` | floats 99-100/100, int8 84/100 | fp16 tiling penalty at bad N (real); others ==MaxCut; int8 fails only N<=500 |
| CPU MaxCut | `cpu_periter_after.csv` | fp16/fp64/int8 100/100, fp32 99/100 | CPU beats GPU below N~500 (dispatch floor) |
| CPU QUBO | `cpu_interleaved.csv` | floats 100/100, int8 84/100 | ==MaxCut for every dtype (interleaved: fp16 -0.2%, fp32 +0.7%, fp64 +0.4%, int8 +1.9% mean); int8 small-N quality pattern identical to GPU |

CPU to-convergence: 9-160 ms (MaxCut) / 9-170 ms (QUBO) vs GPU 6-59 ms — GPU wins
from N~500 up; at N=100 the CPU (9 ms) beats the GPU (27 ms) because 82 iterations of
dispatch floor dominate. int8 QUBO failing 84/100 identically on both devices confirms
the small-N quality loss is the int8 linear-term quantization, not device behavior.
Domain bit-identity (old vs new code) verified for both domains, all dtypes, both devices.

## CPU time-to-convergence: trend explained (setup-dominated at large N)

The CPU convergence totals grow faster with N than iters x per-iter predicts — flagged
as an "odd trend" and verified by re-measurement with 1-step setup probes
(`cpu_conv_v2.csv`, `cpu_conv_decomposition.png`, OC-stamped clean):

- **The timed region includes integrator/window construction**, which is O(N^2)
  (float32 conversion copy for the scale-parameter sum, state allocation, int8's float
  matrix copy). Negligible for 1000-step runs; at converged iteration counts (5-7
  steps) it is **23-64% of the measured total at N>=4000** (fp64/int8 worst, fp16
  mildest since its iterations dominate).
- Decomposition validates: total ~= setup(probe) + iters x per-iter (clean interleaved
  values) within ~+/-15% everywhere.
- Reproducibility: v2 confirms v1's shape; v1's fp32/fp64/int8 absolute levels were
  15-40% session-inflated (measured in the degraded-state session), while fp16 rows
  reproduce exactly (its unoptimized kernel is insensitive to the memory-state drift).
  v2 is the authoritative CPU MaxCut convergence dataset.
- For the MIMO application this setup cost is real (each channel realization = new J
  matrix = new construction), but papers should report the two components separately;
  the probes are in the CSV as `__setup_probe__` rows.

## Locked NCU profiles v2 (2026-07-17, post-reboot, oc3=0 throughout)

8 profiles (`sb_profile/*_locked2.txt`), paper operating point, SM frequency
1.00-1.01 GHz in-kernel for every config. Recurring per-step GEMM (one-off init
kernels median-filtered out):

| dtype | N | agents | dur (us) | mem% | SM% |
|---|---|---|---|---|---|
| fp16 | 1000 | 1 | 36.7 | 65 | 24 |
| fp16 | 1000 | 50 | 58.9 | 73 | 17 |
| fp16 | 4000 | 1 | 351.7 | 86 | 37 |
| fp16 | 4000 | 50 | 550.7 | 76 | 24 |
| fp32 | 1000 | 1 | 68.3 | 67 | 13 |
| fp32 | 1000 | 50 | 161.4 | 76 | 61 |
| fp32 | 4000 | 1 | 700.2 | 84 | 21 |
| fp32 | 4000 | 50 | 1711.7 | 68 | 72 |

- **fp32/fp16 = 1.86-1.99x at agents=1** — the memory-bound byte ratio (both ~85%
  memory throughput at N=4000).
- **The gap widens with batch: 2.74x (N=1000) and 3.11x (N=4000) at agents=50** —
  batched fp32 shifts toward compute-bound (SM 61-72%, no tensor cores) while fp16
  stays memory-bound on tensor cores (SM 17-24%). Precision matters *more* under
  batching: this is Table 2's headline.
- fp16 kernel-level batch growth 1.57-1.60x (a1->a50) — the "free batching" claim
  remains wall-clock-only, as JETSON_TODO_SEC7 requires.
- **F3 answered: Orin's NCU exposes no dram__ counters.** The MemoryWorkloadAnalysis
  section (collected via --dram on one profile) contains only relative percentages
  (Mem Busy, Max Bandwidth %) and L1/L2 hit rates — no absolute DRAM traffic. The
  "Memory% = L2" caveat is permanent on this platform.

## Batch scaling v4 — B* for fp16 AND fp32, all sizes (Table 2 refresh)

`batch_scaling_v4.csv` (free = <=1.15x own a=1 floor, cheap coarse probes with
full-fidelity confirmation of every SLOW verdict, bisection refinement):

| N | fp16 B* | fp16 t@B* (ms) | fp32 B* | fp32 t@B* (ms) |
|---|---|---|---|---|
| 100 | 7168 | 0.378 | 3584 | 0.365 |
| 500 | 1280 | 0.370 | 448 | 0.372 |
| 1000 | 608 | 0.376 | 128 | 0.342 |
| 1500 | 256 | 0.343 | 32 | 0.341 |
| 2000 | 224 | 0.390 | 1 | 0.332 |
| 2500 | 96 | 0.380 | 1 | 0.364 |
| 3000 | 96 | 0.390 | 1 | 0.514 |
| 3500 | 32 | 0.493 | 1 | 0.662 |
| 4000 | 32 | 0.458 | 1 | 0.777 |
| 4500 | 32 | 0.768 | 1 | 1.001 |

- **fp32's free-batch window collapses to 1 from N=2000** (earlier than predicted):
  its per-agent GEMM cost exceeds the dispatch-floor headroom without tensor cores.
  fp16 sustains B* = 32-96 through the largest sizes — precision buys batch headroom,
  reinforcing Table 2's story from the kernel side.
- v3 anchors reproduced exactly (fp16 N=100: 6912; N=1000: 576); floors match the
  locked baselines everywhere.
- Final run: **monotonic non-increasing for both dtypes** (script-verified), zero new
  OC events, all verdicts min-of-3 at full fidelity, coarse climbs capped at 2x the
  previous size's B*. Anchors within one bisection step of prior runs (7168 vs 6912
  at N=100; 608 vs 576 at N=1000 — min-of-3 filters jitter, admitting slightly more
  headroom).
- First v4 attempt was discarded: single-shot cheap probes produced false SLOW
  verdicts (e.g. fp16 N=100 B*=31); the script now confirms every SLOW at
  300-step best-of-2 before truncating a scan.

## Batch scaling v3 (refined max free batch)

`batch_scaling_v3.csv` (fp16, free = <=1.15x the agents=1 floor, bisection to ~6%):
**max free batch = 6912 agents at N=100** (first slow: 7168) and **576 at N=1000**
(first slow: 608). oc3 = 0 throughout (post-reboot session).

## Batch scaling v2 (fixed code, locked clocks)

`batch_scaling_v2.csv` (fp16, 300 fixed steps): N=100 is wall-clock flat
(0.31-0.35 ms/iter) through 4096 agents. N=1000 is flat (~0.31) through 512 agents
with the knee at 1024 (0.69 ms, 2.2x), then ~0.7-0.8 us/agent/iter linear. Threshold
location confirms the earlier claim; knee magnitude is larger than the June data
(2.2x vs 1.68x) because the post-sync-fix floor is lower. Note the kernel-level
caveat (JETSON_TODO_SEC7.md): "free" batching is a wall-clock statement — the
per-step GEMM itself grows ~1.6x from a1 to a50; it hides under the dispatch floor.

**OC correction to the commit message of 9d7563f**: the oc3 counter was static (1918)
through the N=1000 a=1024 knee — the threshold data is throttle-clean — but fired
16 events during a=2048 and 29 during a=4096. Those two rows are throttle-tainted
(absolute values suspect, beyond the knee, conclusions unaffected). This is also the
first observation that a large GPU-only load (2048+ agent fp16 GEMM at N=1000) can
trip the over-current limit by itself, previously seen only under combined CPU+GPU
load.

## MIMO latency framing: not fast enough

For MIMO detection the relevant compute budget is on the order of one 5G NR slot
(**0.5 ms** at 30 kHz SCS; 1 ms at 15 kHz). Even in the best case measured here —
maximum locked clocks, sync-free integrator, single agent, the sweet-spot problem size
(N≈1500) — a full SB solve takes **≈6 ms**, i.e. **≥12x over budget**, and realistic
sizes/agent counts are 25-100x over. A single iteration alone (0.33 ms) nearly consumes
the slot budget. Conclusion for the paper: with this library on Jetson Orin-class
hardware, SB cannot meet per-slot MIMO detection latency; closing the gap requires
eliminating the per-iteration dispatch floor (CUDA Graphs / fused kernels), true int8
tensor-core GEMM, and/or batching many detection problems per solve — not just dtype
choice.

## Remaining notes

- The residual int8-vs-fp32 per-iteration offset (~0.35 ms) is the extra fixed-point
  elementwise kernels. Getting int8 *below* fp32 requires a true int8 GEMM
  (`torch._int_mm` on the Orin's int8 tensor cores); bSB's activation is already int8 so
  it is feasible, but it changes numerics and needs dimension padding.
- Separate issue (not addressed here, documented 2026-07-04 analysis): the int8
  requantization `(out_fp32 * 64).to(torch.int8)` wraps modulo 256 instead of
  saturating. At high β this masks the coherent collapse fp32 shows in the phase
  diagrams — int8's apparent high-β robustness there is an artifact. A
  `round().clamp_(-127,127)` fix would change int8 phase behavior and should be
  evaluated separately; the benchmarks above use the wrap semantics unchanged.
