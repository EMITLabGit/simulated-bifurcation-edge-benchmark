"""Tabu search for MIMO detection (Ising with real J, h), BER vs SB and MMSE (CPU).
E(s) = -1/2 s^T J s - h^T s; flip gain g_i = -dE_i = -2 s_i f_i, f = J s + h. Same tabu rules as MaxCut tabu."""
import sys, numpy as np, numba as nb, time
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
Bn = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
print("cfg snr | MMSE | SB K=50 | tabu(rand) M=N,2N,4N | tabu(MMSE start) M=0.5N,N,2N | ML")
for mod, Nt, Nr, snrs in (("qpsk", 16, 16, (8, 10, 12)), ("qpsk", 32, 32, (8, 10, 12))):
    N = 2 * Nt
    for snr in snrs:
        rng = np.random.default_rng(1000 + snr + 10 * Nt)
        d = gen_batch(Bn, Nt, Nr, mod, snr, rng); bits = spins_to_bits(d["s"], mod)
        ber = lambda s: (spins_to_bits(s, mod) != bits).mean()
        xm = mmse_detect(d); J, h, _, _ = to_ising(d)
        r = [f"{(xr_to_bits(xm, mod) != bits).mean():.4f}", f"{ber(sb_detect(J, h, K=50, dt=1.0, seed=snr)):.4f}"]
        s_r = np.where(rng.random((Bn, N)) < .5, -1.0, 1.0); s_m = xr_to_spins(xm, mod).astype(np.float64)
        ten = max(2, N // 8)
        r.append(" ".join(f"{ber(tabu_ising(J, h, s_r, M, ten, 1)):.4f}" for M in (N, 2 * N, 4 * N)))
        r.append(" ".join(f"{ber(tabu_ising(J, h, s_m, M, ten, 1)):.4f}" for M in (N // 2, N, 2 * N)))
        if Nt == 16:
            xsd, cap, _ = sphere_decode(d, 300000); r.append(f"{(xr_to_bits(xsd, mod) != bits).mean():.4f}")
        print(f"{mod} {Nt}x{Nr} {snr} |", " | ".join(r), flush=True)
