"""BER vs SNR on i.i.d. Rayleigh: ZF, MMSE, SB (bSB, 1 agent unless noted), ML (sphere decoder, where tractable).
Usage: python3 ber_sweep.py out.csv [B]      (CPU only; ~10-20 min for the default grid)"""
import sys, csv, time, numpy as np
from mimo_ising import *
out = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
CFG = [  # (mod, Nt, Nr, snrs, sb settings list[(label, K, dt, reg, agents)], run_ml)
    ("qpsk", 16, 16, [0, 4, 8, 12, 16], [("SB K=25", 25, 1.0, 0, 1), ("SB K=50", 50, 1.0, 0, 1), ("SB K=100", 100, 1.0, 0, 1)], True),
    ("qpsk", 32, 32, [0, 4, 8, 12, 16], [("SB K=25", 25, 1.0, 0, 1), ("SB K=50", 50, 1.0, 0, 1), ("SB K=100", 100, 1.0, 0, 1)], False),
    ("qpsk", 16, 32, [-4, -2, 0, 2, 4, 6], [("SB K=50", 50, 1.0, 0, 1)], True),
    ("16qam", 16, 16, [10, 14, 18, 22, 26], [("SB K=100", 100, 1.0, 0, 1), ("RSB reg=20 K=100", 100, 1.0, 20, 1),
                                            ("RSB reg=20 K=100 x8 agents", 100, 1.0, 20, 8)], True),
]
w = csv.writer(open(out, "w", newline="")); w.writerow(["mod", "Nt", "Nr", "snr_db", "detector", "ber", "n_bits", "ml_capped_frac"])
for mod, Nt, Nr, snrs, sbs, run_ml in CFG:
    for snr in snrs:
        t0 = time.time(); rng = np.random.default_rng(1000 + snr + 100 + 10 * Nt + Nr)
        d = gen_batch(B, Nt, Nr, mod, snr, rng); bits = spins_to_bits(d["s"], mod); nb_ = bits.size
        row = lambda name, bh, cap="": w.writerow([mod, Nt, Nr, snr, name, f"{(bh != bits).mean():.6g}", nb_, cap])
        xm = mmse_detect(d)
        row("ZF", xr_to_bits(zf_detect(d), mod)); row("MMSE", xr_to_bits(xm, mod))
        for lab, K, dt, reg, ag in sbs:
            J, h, _, _ = to_ising(d, reg, xm)
            row(lab, spins_to_bits(sb_detect(J, h, K=K, dt=dt, agents=ag, seed=snr + 100), mod))
        if run_ml:
            xsd, cap, _ = sphere_decode(d, 300000)
            row("ML (sphere)", xr_to_bits(xsd, mod), f"{cap.mean():.3f}")
        print(f"{mod} {Nt}x{Nr} {snr} dB done in {time.time()-t0:.0f}s", flush=True)
print("BER-SWEEP-COMPLETE")
