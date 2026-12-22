"""BER vs SNR: MMSE, SB (bSB const, K=50, dt=1), tabu from MMSE start (M=N, 2N), ML (sphere decoder, node cap).
Same channel model and tabu rules as the Jetson kernels. Output CSV rows."""
import sys, time, numpy as np, numba as nb
from mimo_ising import *
@nb.njit(cache=True, fastmath=True)
def tabu_ising(J, h, s0, moves, tenure, seed):
    np.random.seed(seed); B, N = s0.shape; out = np.empty_like(s0)
    for b in range(B):
        s = s0[b].copy(); f = J[b] @ s + h[b]
        E = -0.5 * (s @ (J[b] @ s)) - h[b] @ s; best = E; bs = s.copy()
        until = np.zeros(N, np.int64)
        for m in range(moves):
            bi = -1; bg = -1e300
            for i in range(N):
                g = -2.0 * s[i] * f[i]
                if (until[i] <= m or E - g < best) and g > bg: bg = g; bi = i
            si = s[bi]
            for j in range(N): f[j] -= 2.0 * si * J[b, bi, j]
            s[bi] = -si; E -= bg
            until[bi] = m + tenure + np.random.randint(3)
            if E < best: best = E; bs[:] = s
        out[b] = bs
    return out
B = int(sys.argv[1]); cfgs = sys.argv[2].split(",")   # e.g. qpsk16,qpsk32,qam16
SPEC = {"qpsk16": ("qpsk", 16, range(0, 21, 2), 200000, 0), "qpsk32": ("qpsk", 32, range(0, 21, 2), 200000, 8),
        "qam16": ("16qam", 16, range(4, 29, 2), 200000, 14)}
print("cfg,snr_db,B,bits,mmse,sb_k50,tabu_mN,tabu_m2N,ml,ml_capped_frac,t_ml_s", flush=True)
for c in cfgs:
    mod, Nt, snrs, cap, mlmin = SPEC[c]; N = 2 * Nt if mod == "qpsk" else 4 * Nt
    for snr in snrs:
        rng = np.random.default_rng(7000 + snr + 100 * Nt + (1 if mod != "qpsk" else 0))
        d = gen_batch(B, Nt, Nt, mod, snr, rng); bits = spins_to_bits(d["s"], mod)
        ber = lambda s: (spins_to_bits(s, mod) != bits).mean()
        xm = mmse_detect(d); J, h, _, _ = to_ising(d)
        s_m = xr_to_spins(xm, mod).astype(np.float64); ten = max(2, N // 8)
        r = [(xr_to_bits(xm, mod) != bits).mean(), ber(sb_detect(J, h, K=50, dt=1.0, seed=snr)),
             ber(tabu_ising(J, h, s_m, N, ten, 1)), ber(tabu_ising(J, h, s_m, 2 * N, ten, 1))]
        if snr >= mlmin:
            t0 = time.time(); xsd, capped, _ = sphere_decode(d, cap); t = time.time() - t0
            r += [(xr_to_bits(xsd, mod) != bits).mean(), capped.mean()]
        else: r += [float("nan"), float("nan")]; t = 0.0
        print(f"{c},{snr},{B},{bits.size}," + ",".join(f"{v:.3e}" for v in r) + f",{t:.1f}", flush=True)
