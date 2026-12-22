"""Write a problems.bin for sb_mimo (+ a .npz with ground truth for eval_kernel.py).
Usage: python3 gen_problems.py out_prefix MOD Nt Nr SNR_dB n_groups G K [dt] [reg]
  G problems share one channel H (block fading over a PRB group; 144 = 12 subcarriers x 12 data symbols).
  One 100 MHz / 30 kHz slot = 273 PRBs -> n_groups=273, G=144 (39,312 detection problems).
Spins are zero-padded to N=32 or 64 (padded spins have J=h=0 and are dropped at evaluation)."""
import sys, struct, numpy as np
from mimo_ising import *
pre, mod, Nt, Nr, snr, ng, G, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
dt = float(sys.argv[9]) if len(sys.argv) > 9 else 1.0
reg = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
rng = np.random.default_rng(12345)
d = gen_grouped(ng, G, Nt, Nr, mod, snr, rng); B = ng * G
xm = mmse_detect(d)
J, h, _, _ = to_ising(d, reg, xm)
n = J.shape[1]; Np = 32 if n <= 32 else 64
assert n <= 64, "N > 64 not supported by the kernel"
Jc, hc = sb_scale(J, h)
x0, y0 = sb_init(B, 1, n, 0.1, None, seed=7); x0, y0 = x0[:, 0], y0[:, 0]
pad = lambda a: np.pad(a, ((0, 0), (0, Np - n))).astype(np.float32)
Jg = Jc[::G]                                                   # J identical within a group
assert np.allclose(Jc.reshape(ng, G, n, n), Jg[:, None]), "J must be shared within a group"
Jp = np.zeros((ng, Np, Np), np.float32); Jp[:, :n, :n] = Jg
with open(pre + ".bin", "wb") as f:
    f.write(struct.pack("<5if", 0x53424D31, B, Np, K, G, dt))
    for a in (Jp, pad(hc), pad(x0), pad(y0)):
        f.write(np.ascontiguousarray(a, np.float32).tobytes())
# numpy reference with identical init (float32, different summation order)
xs = sb_core(Jc, hc, x0[:, None], y0[:, None], K, dt)[:, 0]
np.savez_compressed(pre + ".npz", s=d["s"], mod=mod, n=n, s_mmse=xr_to_spins(xm, mod), s_np=np.where(xs >= 0, 1, -1).astype(np.int8),
                    bits=spins_to_bits(d["s"], mod))
print(f"wrote {pre}.bin: B={B} N={n} (padded {Np}) K={K} G={G} dt={dt} reg={reg}; "
      f"numpy-SB BER {(spins_to_bits(np.where(xs>=0,1.,-1.),mod)!=spins_to_bits(d['s'],mod)).mean():.4g}, "
      f"MMSE BER {(spins_to_bits(xr_to_spins(xm,mod),mod)!=spins_to_bits(d['s'],mod)).mean():.4g}")
