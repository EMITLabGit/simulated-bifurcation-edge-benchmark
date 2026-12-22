# Run 6: simulated annealing (SA) on the Jetson

This kit produces the SA numbers that the reframed paper marks as TODO: SA latency on one Arm core,
throughput on six cores and on the GPU, energy per solve at the common quality (eta about 0.91),
and long-run time to 99% success (TTS99) against the same best-known cuts as Table XIV.
It uses the same graphs (seeds 6000-6009, 100 to 4500 nodes), the same eta definition, the same
timers, core pinning, power sampler and section-per-process layout as the run 3 tabu campaign and the
run 5 tenure rerun.

## Before you start (from a text console, not the desktop)

1. Press Ctrl+Alt+F3 and log in.
2. `sudo systemctl isolate multi-user.target`   (stops the desktop; it keeps the GPU about 29% busy)
3. `sudo jetson_clocks`                         (must come after step 2, which resets the clocks)
4. Unpack the kit: `mkdir -p ~/edge_kit/run6_sa && tar xzf sa_kit.tgz -C ~/edge_kit/run6_sa`
5. Optional 2-minute dry run: `cd ~/edge_kit/run6_sa && SMOKE=1 bash run_sa.sh`
   (last line should read `SA-RUN-FINISHED`; results go to a separate `run6_sa_smoke` folder)

## Run

```
cd ~/edge_kit/run6_sa
nohup setsid bash run_sa.sh > run_sa_console.log 2>&1 &
```

You can log out. Progress: `cat ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run6_sa/status.txt`.
It is done when status.txt ends with `SA-RUN-FINISHED` and a sha256 line.
Expected time is about 1.5 to 3 hours; the GPU long runs (`tts_gsa`) are the least certain part.
To split it: `SECTIONS="idle tabu1 sa1 sa1e sa6 ctl" bash run_sa.sh` first, then
`SECTIONS="gsa tts_sa tts_gsa" bash run_sa.sh` (the self-check runs first every time; each section
rewrites only its own CSV). Afterwards `sudo systemctl isolate graphical.target` brings the desktop back.

The script refuses to start (and says why in status.txt) if the GPU clocks are not locked, the desktop
is running, or the board is not quiet (GPU load above 2% or CPU above 10% over 5 s). `FORCE=1` overrides.
It also stops before any timing if the CPU self-check fails, and skips the GPU sections if the GPU
self-check fails.

## What to send back

`~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run6_sa_results.tgz` and its sha256 (last line of
status.txt). `summary.txt` inside it has every table; the raw CSVs let anything be recomputed.

## What it measures (sections, in order)

| Section | What | Paper use |
|---|---|---|
| check | C SA == plain reference SA step for step (both orders); returned cuts == independent recount; GPU SA == C SA chain for chain | trust |
| idle | idle module power | energy above idle |
| tabu1 | 1-core tabu at 0.5N, identical to run 3 (control: times and eta must match run 3) | same-session comparison |
| sa1 | 1-core SA latency, sweep ladder 1-32, 10 graphs x 3 runs x 5 repeats, both proposal orders; p99 at 16 sweeps | Table tab:cpugpu SA latency row, Fig. edge |
| sa1e | 1-core energy per solve, back-to-back for 2 s | energy |
| sa6 | 6 processes on cores 0-5, as run 3 tabu6 | Table tab:cpugpu SA 6-core row |
| gsa | GPU SA, B problems per launch (one block each), best threads; B=1 is GPU latency | GPU SA TODO |
| tts_sa | 1000/2000/4500 x 5 graphs x 30 runs per budget, 16 to 4096 sweeps | Table tab:tts99 SA column |
| tts_gsa | GPU SA best of 16 chains, 10 replays per budget, as GPU tabu-16 | Table tab:tts99 (new GPU SA entry) |
| ctl | 1-core tabu N/20 on graph 6000, same seeds as the tenure rerun (cuts must match exactly) | board-state control |

`ana_sa.py` then reports, per size, the fewest sweeps at which SA's mean eta reaches the same-session
tabu 0.5N eta, with its time, so the matched-quality comparison needs no hand-picking.

## Solver choices

- Schedule: the paper's T0 = 0.25 sqrt(N), T1 = 0.1 T0 (best of 20 schedules in tuning-check/; rechecked
  for the sequential order on 1000/2000/4500 nodes: best or within 0.015 eta of the best of 12 schedules
  at 8 to 256 sweeps, tests/t_schedule_sequential.py).
- Proposal order: sequential sweeps with one temperature per sweep (as run 5a's Jetson SA). It reaches
  eta 0.91 in about 8 sweeps where the random-site order of the paper's x86 SA (heuristics.sa) needs about
  16, so it is the fairer "best SA". sa1 also times the random-site order so both can be quoted.
- Code: sa6_c.c (C, int8 matrix, int16 fields: an accepted flip updates 8 fields per NEON instruction),
  sa_gpu.cu (one block per chain, rejections need no synchronization). The best state is rebuilt from a
  flip log at the end instead of being copied on every improvement; this is inside the timed call.
- Random numbers: splitmix64, the same stream in C, CUDA and the Python reference, so every proposal and
  every accept/reject can be checked exactly.

## Verification done in the cloud (x86, 2026-12-18)

| Check | Result |
|---|---|
| C SA vs plain reference SA (refsa.py, recomputes each gain from the matrix), 8-100 nodes, 1/4/16 sweeps, both orders | PASS 120/120: identical best cut and spins |
| Every returned cut vs independent edge recount | PASS, all |
| Exact optimum by brute force (16-24 nodes, 12 graphs) | SA hits it on 12/12, never above |
| N=60 set (100 graphs, stored ground states) | SA best of 20 equals the ground state on 100/100, never above |
| Random-site order vs the paper's numba heuristics.sa (1000/2000 nodes, 4/16/64 sweeps) | same mean cut within 0.6 standard errors; C is 2x faster |
| GPU kernel | compiles for sm_87 (clang + ptxas); correctness is checked on the Jetson by `check` (no GPU here) |

Test scripts are in tests/ (`python3 tests/t_c_vs_reference.py .` after `bash build.sh`).

## Files

sa6_c.c, csa.py (CPU SA) · sa_gpu.cu, gsa.py (GPU SA) · refsa.py (reference) · bench_sa.py (sections) ·
ana_sa.py (tables) · run_sa.sh (driver, quiet gate) · common.py, power.py, ctabu.py, tabu_c.c (unchanged
copies from run 5) · tests/
