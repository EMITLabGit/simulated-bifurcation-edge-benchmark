"""Write a K-best problem file for kbest.cu: same channels/seed as the tabu MIMO kit (gen_tabu.py, rng 12345),
so BER is comparable. Usage: python3 gen_kbest.py out_prefix MOD Nt Nr SNR_dB n_groups G
bin: int32 magic=0x4B424531, B, n (real dims = 2Nt), G, nA ; float64 A[nA] ; float64 R[ng][n][n] ;
     float64 z[B][n] (= Q^T y) ; int32 perm[ng][n]   (sorted QR per group, from kbest_ref.sqrd)"""
import sys, struct, numpy as np
from mimo_ising import gen_grouped, spins_to_bits
from kbest_ref import sqrd
pre, mod, Nt, Nr, snr, ng, G = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
rng = np.random.default_rng(12345)
d = gen_grouped(ng, G, Nt, Nr, mod, snr, rng); B = ng * G; n = 2 * Nt
A = np.array([-1.0, 1.0]) / np.sqrt(2) if mod == "qpsk" else np.array([-3.0, -1, 1, 3]) / np.sqrt(10)
R = np.zeros((ng, n, n)); z = np.zeros((B, n)); P = np.zeros((ng, n), np.int32)
for g in range(ng):
    Q, Rg, p = sqrd(d["Hr"][g * G]); R[g] = Rg; P[g] = p
    z[g * G:(g + 1) * G] = d["yr"][g * G:(g + 1) * G] @ Q
with open(pre + ".bin", "wb") as f:
    f.write(struct.pack("<5i", 0x4B424531, B, n, G, len(A))); f.write(A.tobytes()); f.write(R.tobytes()); f.write(z.tobytes()); f.write(P.tobytes())
np.savez_compressed(pre + ".npz", mod=mod, n=n, A=A, bits=spins_to_bits(d["s"], mod))
print(f"wrote {pre}.bin B={B} n={n} nA={len(A)} G={G}")
