# Run 9: SB with the mean edge weight removed

Ballistic SB on J = -(A - mean(A)), time step 1.25, run against the earlier SB setting ("baseline": the
constant-coefficient loop, K = 52) as a control in the same session.

    bash run9.sh            full run, about 25 minutes, needs the quiet board (desktop stopped, sudo jetson_clocks)
    SMOKE=1 bash run9.sh    short dry run
    bash run9b_tts.sh       repeats only the high-quality (tts) section, up to 3 tries, stops at the first
                            try with no over-current event

Sections (`bench9.py`): `check` (fused kernel against a float64 reference and an independent recount),
`idle`, `fused` (one-solve latency), `fbatch` (throughput and energy), `tts` (time to 95/99/99.5% success,
PyTorch CUDA graph FP16), `cpu` (six CPU cores), `n60` (60-node task). `ana9.py` scores everything against
the best-known cuts; `refold.py` rebuilds those cuts with this run's cuts included.

Paper use: the single-solve latency and throughput/energy of SB come from run 9 (`results/run9_fused_k20.csv`);
the time-to-99% SB rows come from the clean repeat run 9b (`results/run9b_tts99_new_sb.csv`), whose cuts
are identical to run 9's. Run 9 had 28/28 checks pass.
