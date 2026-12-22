"""Write tabu_problems.bin + .npz for tabu_mimo.cu. Same channel/seed as gen_problems.py (SB kit), so BER
is comparable with the SB results. Usage: python3 gen_tabu.py out_prefix MOD Nt Nr SNR_dB n_groups G
bin: int32 magic=0x54424D31, B, N(padded 32/64), G, n_real ; float Jc[B/G][N][N] ; float hc[B][N] ; int8 s_mmse[B][N]"""
import sys, struct, numpy as np
from mimo_ising import *
pre, mod, Nt, Nr, snr, ng, G = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
rng = np.random.default_rng(12345)
d = gen_grouped(ng, G, Nt, Nr, mod, snr, rng); B = ng * G
xm = mmse_detect(d); J, h, _, _ = to_ising(d)
n = J.shape[1]; Np = 32 if n <= 32 else 64
Jc, hc = sb_scale(J, h)
Jg = Jc[::G]; assert np.allclose(Jc.reshape(ng, G, n, n), Jg[:, None])
Jp = np.zeros((ng, Np, Np), np.float32); Jp[:, :n, :n] = Jg
hp = np.zeros((B, Np), np.float32); hp[:, :n] = hc
sm = xr_to_spins(xm, mod).astype(np.int8); sp = np.ones((B, Np), np.int8); sp[:, :n] = sm
with open(pre + ".bin", "wb") as f:
    f.write(struct.pack("<5i", 0x54424D31, B, Np, G, n)); f.write(Jp.tobytes()); f.write(hp.tobytes()); f.write(sp.tobytes())
np.savez_compressed(pre + ".npz", mod=mod, n=n, bits=spins_to_bits(d["s"], mod), s_mmse=sm)
print(f"wrote {pre}.bin B={B} N={n} pad {Np}; MMSE BER {(spins_to_bits(sm.astype(float), mod) != spins_to_bits(d['s'], mod)).mean():.4g}")
