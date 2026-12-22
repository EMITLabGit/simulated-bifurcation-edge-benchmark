import sys, numpy as np
exec(open('mlfix.py').read().split('\nB = int(sys.argv[1])')[0])
B=2000; Nt=16; mod="16qam"; N=64
print("snr,M,ber")
for snr in (20,24,28):
    rng = np.random.default_rng(7000 + snr + 100 * Nt + 1)
    d = gen_batch(B, Nt, Nt, mod, snr, rng); bits = spins_to_bits(d["s"], mod)
    xm = mmse_detect(d); J, h, _, _ = to_ising(d); s_m = xr_to_spins(xm, mod).astype(np.float64)
    for M in (2*N, 4*N, 8*N, 16*N):
        for ten in (N//8, N//4):
            s2 = tabu_ising(J, h, s_m, M, ten, 1)
            print(snr, M, ten, f"{(spins_to_bits(s2, mod) != bits).mean():.3e}", flush=True)
