"""BER of kbest.cu decisions. Usage: python3 eval_kbest.py prefix out.bin label [other.bin]  (other: count differing problems)"""
import sys, numpy as np
from mimo_ising import xr_to_bits
pre, o, lab = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(pre + ".npz"); n = int(z["n"]); mod = str(z["mod"]); A = z["A"]; B = z["bits"].shape[0]
idx = np.fromfile(o, np.int8).reshape(B, n)
ber = (xr_to_bits(A[idx], mod) != z["bits"]).mean()
msg = f"{lab}: BER {ber:.4g} over {z['bits'].size} bits"
if len(sys.argv) > 4:
    j = np.fromfile(sys.argv[4], np.int8).reshape(B, n); msg += f" | problems differing from {sys.argv[4].split('/')[-1]}: {(idx != j).any(1).sum()} / {B}"
print(msg)
