# Jetson revision results, 2026-12-13

JetPack 6.2.1 (L4T 36.4.7), CUDA 12.6, PyTorch 2.5.0a0 nv24.08, MAXN_SUPER, jetson_clocks locked.

- `final_tts_eta.csv`: 2000 rows. N<=1000 from `repeat_small.csv`; N=1500-4500 from `tts_eta.csv`;
  N=4500 int8/int8_rn/fp64 from `supp_4500_*.csv`.
- `final_tail.csv`: 40000 rows. N<=1500 from `tail.csv`; N>=2000 from `tail_fast.csv`.
- `baselines.csv`: SA and tabu, one Arm core, float64, 3 seeds, 6 sizes. Tabu time per checkpoint is
  prorated by move count from one timed run.
- Raw files are kept beside these. `tts_eta.csv` N<=1000 is superseded, not deleted: its first minute
  overlapped desktop GPU use. `tail_fast_attempt1.csv` is a discarded run under desktop contention.

Changes from the original scripts (originals in `scripts_original/`):
- Graphs held as uint8 and converted back to float64 per solve; GPU cache freed between configurations.
- `jetson_tail_fast.py` builds the Ising problem once per configuration. The skipped work is outside the timer.
  In a side-by-side check at N=2000 (FP32) the median differed by 1% at 32 agents and up to 4% at 1 agent.
- `repeat_small`, `supp_4500_*` and `tail_fast` waited before each configuration until a fixed N=2000 probe ran
  at its uncontended speed (p90 <= 23.2 ms). No configuration was measured after a failed probe.
  `tail.csv`, the rest of `tts_eta.csv` and `baselines.csv` had no such gate.
- The tail runs record over-current (oc3) events but do not repeat affected solves; the TTS runs do repeat them.
