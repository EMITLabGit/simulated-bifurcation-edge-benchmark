# MIMO detection with SB: Jetson feasibility kit

**Private.** Do not push to the public benchmark repo.

## Run it on the Jetson (about 10 to 20 min, no long runs)

```bash
sudo jetson_clocks                 # once per boot; close desktop GPU apps
cd mimo                            # this folder (from mimo_jetson_kit.zip or the private repo)
bash run_jetson.sh                 # writes mimo_results_<host>_<date>.tar.gz and results/summary.txt
```

The only dependency is `numba`, which the earlier baselines run already installed (`pip3 install numba` if it's missing).
`nvcc` is taken from `PATH` or from `/usr/local/cuda/bin`. Send back the tar.gz, or just paste `results/summary.txt`.

## What it measures

| Case | Problem | Spins N | K |
|---|---|---|---|
| q16 | 16x16 QPSK, 10 dB | 32 | 50 |
| q32 | 32x32 QPSK, 10 dB | 64 | 50 |
| m16 | 16x16 16-QAM, regularised SB, 20 dB | 64 | 100 |

For each case, one batch is one 5G slot at 100 MHz / 30 kHz: 273 PRBs x 144 REs = 39,312 detection problems.
H is shared within each PRB (block fading), so J is shared by 144 problems.

1. `verify`: GPU spins vs the CPU reference (same arithmetic), plus BER vs MMSE (`eval_kernel.py`).
2. `latency`: one problem, K = 0 to 200. The per-iteration slope (GPU events and host wall clock) answers the 10 us/iteration question.
3. `throughput`: the whole slot, at K/2, K and 2K, over 5 thread layouts. The batch time is converted into how much bandwidth SB can detect in real time.
4. Optional: `torch_graph_sb.py` runs the same loop as ordinary PyTorch ops, eager vs. one CUDA graph. It shows how far CUDA graphs alone get without fusing.

## Files

| File | Purpose |
|---|---|
| `mimo_ising.py` | Rayleigh channel, MIMO-to-Ising mapping (QPSK, 16-QAM, regularised), batched bSB, ZF/MMSE, sphere decoder (exact ML) |
| `test_mapping.py` | Checks that the Ising energy equals the ML cost, the sphere decoder equals brute-force ML, and the bit mapping round-trips |
| `sb_mimo.cu` | Fused persistent bSB kernel (J row in registers, x double-buffered in shared memory, one sync per iteration), CPU reference, benchmark modes |
| `gen_problems.py`, `eval_kernel.py` | Writes problem files and scores the kernel's output |
| `ber_sweep.py`, `plot_ber.py` | CPU BER vs SNR curves (`ber_cpu.csv`, `ber_cpu.png`) |
| `summarize.py` | Reduces `results/` to the go / no-go numbers |
