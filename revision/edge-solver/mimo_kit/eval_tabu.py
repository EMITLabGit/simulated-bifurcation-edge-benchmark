import sys, numpy as np
from mimo_ising import spins_to_bits
pre, sp = sys.argv[1], sys.argv[2]; lab = sys.argv[3] if len(sys.argv) > 3 else sp
z = np.load(pre + ".npz"); n = int(z["n"]); mod = str(z["mod"]); B = z["bits"].shape[0]; Np = 32 if n <= 32 else 64
g = np.fromfile(sp, np.int8).reshape(B, Np)[:, :n].astype(float)
ber = lambda s: (spins_to_bits(s, mod) != z["bits"]).mean()
print(f"{lab}: BER {ber(g):.4g} | MMSE {ber(z['s_mmse'].astype(float)):.4g}")
