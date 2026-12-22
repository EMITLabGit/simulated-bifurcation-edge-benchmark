# Run 8: K2000 on the Jetson

This kit runs the standard K2000 benchmark on the Jetson. K2000 is MAXCUT on the complete graph with 2000 nodes and ±1 weights; the best-known cut is 33,337. Published Ising hardware reports TTS99 on it: the time to reach a cut of at least 33,000 with 99% probability. The kit measures that for every solver in the paper, plus energy to solution, so the paper can carry a table of the Jetson against FPGA SB, STATICA, DSSA, the CIM and GPU annealers on the same instance.

## Before you start (from a text console, not the desktop)

1. Press Ctrl+Alt+F3 and log in.
2. `sudo systemctl isolate multi-user.target`
3. `sudo jetson_clocks` (this must come after step 2)
4. `mkdir -p ~/edge_kit && tar xJf k2000_kit.txz -C ~/edge_kit`
5. Optional 2-minute dry run: `cd ~/edge_kit/run8_k2000 && SMOKE=1 bash run_k2000.sh`. The last line should read `K2000-RUN-FINISHED`.

## Run

```
cd ~/edge_kit/run8_k2000
nohup setsid bash run_k2000.sh > run_k2000_console.log 2>&1 &
```

To check progress, run `cat ~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run8_k2000/status.txt`. The run is done when that file ends with `K2000-RUN-FINISHED` and a sha256 line. It should take about 15 to 30 minutes. Afterwards, `sudo systemctl isolate graphical.target` brings the desktop back.

The same quiet gate as run 6 applies: the clocks must be locked, the desktop stopped, and the board idle. `FORCE=1` overrides it.

## What to send back

Send `~/simulated-bifurcation-edge-benchmark/sweep_out/edge/run8_k2000_results.tgz` and its sha256. `summary.txt` inside it already holds the TTS99 table and the published comparison.

## The instance

`K2000.txt` is `benchmarks/maxcut/WK2000_1.rud` from the public code of the Free-Energy Machine paper (github.com/Fanerst/FEM, Shen et al., Nature Computational Science 2025). It is in rudy format, with weights used as stored. These checks were done in the cloud:

- 2000 nodes, 1,999,000 edges, symmetric, zero diagonal, every weight ±1. The total weight is −1040; the int8 sha256 prefix is `2568ae31b5a4ad5b`.
- Long SA and tabu runs on 4 cores reach cuts up to 33,308 and never exceed 33,337, as the instance requires.
- The negated weights would give cuts above 34,000. Weights from the rudy generator with seed 8000 differ from line 4 onward. `NEGATE=1` exists only for other files.

Before any timing, `check` validates the instance again and refuses an invalid one. `summary.txt` flags any cut above 33,337.

## What it measures

| Section | What |
|---|---|
| check | Instance validation. C SA equals the plain reference SA step for step on ±1 graphs. GPU tabu equals C tabu chain for chain on K2000. Every solver's returned cut equals an independent recount. |
| idle | Idle module power. |
| sa_sched | SA schedule check on K2000 at 200 and 1000 sweeps: T0 in {0.35, 0.5, 0.7}·√N, T1 in {0.03, 0.1}·T0. |
| sa1 | One-core SA over 20 to 2000 sweeps, 30 runs per budget. |
| sa6 | Six independent SA processes on cores 0 to 5: aggregate time per solve and power. |
| tabu1 | One-core tabu, tenure N/20, 0.5N to 64N moves, 30 runs. |
| gtabu | GPU tabu, 16 chains per launch (best of 16), 0.5N to 64N moves, 10 replays. |
| sb | GPU ballistic SB (Goto 2021 bSB), FP16 PyTorch CUDA graph, 1/8/32 agents, K from 25 to 800, 100 replays each. |

Every timed region includes the solver's own set-up, as in the paper. Power is the mean VDD_IN over at least 2 s at each configuration. Energy to solution is that power times TTS99, and is also reported above idle.

## Settings and why

- **SA:** T0 = 0.5√N, T1 = 0.1·T0, sequential sweeps. This is the paper's schedule rescaled for ±1 weights, whose local fields are twice as wide as on 0/1 graphs. It was the best or within noise of the best of 27 schedules on ±1 complete graphs, and sa_sched re-checks it on K2000.
- **Tabu:** tenure N/20 = 100, the best of 20 to 400 on ±1 complete graphs and the same rule as the paper's high-quality runs.
- **SB:** bSB with Goto's time step of 1.25, which equals the paper's window rule 0.9·2/√(1 + c|λmin|) with c|λmin| ≈ 1 for ±1 weights.
- **GPU SA** is left out because it lost to its own CPU version in run 6. The fused 1-bit SB kernel is also left out, because it only encodes 0/1 couplings.

## Cloud dry run (x86, 4 cores, no GPU)

This run used the real instance, 10 runs per budget, and SB on the CPU in FP32 for logic only.

- check: PASS.
- One-core SA succeeded on 5/10 runs at 200 sweeps, 8/10 at 500 and 10/10 at 1000. On x86 that is a TTS99 of about 27 ms.
- SB with 32 agents succeeded 10/10 from K = 100, and with 1 agent 9/10 at K = 200.
- Tabu at tenure 100 succeeded on 1 of 6 runs at 4N moves, 4 of 6 at 8N, and 6/6 at 64N.

The GPU sections were not run here. On the Jetson, check proves GPU tabu and SB correct before anything is timed.
