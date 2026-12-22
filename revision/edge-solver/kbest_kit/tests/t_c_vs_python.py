"""C reference (double) vs kbest_ref.kbest (Python, the BER reference) on the same problems: decisions must be
identical. Also C float vs C double. Usage: python3 tests/t_c_vs_python.py ./kbest  (run from kbest_kit/)"""
import sys, subprocess, numpy as np, tempfile, os
sys.path.insert(0, "."); from mimo_ising import gen_grouped
from kbest_ref import kbest
exe = sys.argv[1]; tmp = tempfile.mkdtemp(); fails = 0
for mod, Nt, snr, ng, G in [("qpsk", 16, 10, 4, 24), ("qpsk", 16, 4, 4, 24), ("qpsk", 32, 10, 3, 16), ("16qam", 16, 20, 4, 24), ("16qam", 16, 12, 3, 16)]:
    pre = f"{tmp}/p"; subprocess.run(["python3", "gen_kbest.py", pre, mod, str(Nt), str(Nt), str(snr), str(ng), str(G)], check=True, capture_output=True)
    d = gen_grouped(ng, G, Nt, Nt, mod, snr, np.random.default_rng(12345)); B = ng * G; n = 2 * Nt
    A = np.load(pre + ".npz")["A"]
    for K in [1, 4, 8, 16, 64]:
        xr, _ = kbest(d, K)
        subprocess.run([exe, "ref", pre + ".bin", f"{tmp}/r.bin", str(K)], check=True, capture_output=True)
        subprocess.run([exe, "cpu", pre + ".bin", f"{tmp}/f.bin", str(K), "2"], check=True, capture_output=True)
        r = np.fromfile(f"{tmp}/r.bin", np.int8).reshape(B, n); f = np.fromfile(f"{tmp}/f.bin", np.int8).reshape(B, n)
        same = np.allclose(A[r], xr); df = (r != f).any(1).sum()
        fails += not same
        print(f"{'PASS' if same else 'FAIL'} C_double_vs_python {mod} Nt={Nt} snr={snr} K={K} B={B} | float vs double: {df} problems differ")
print("OVERALL", "PASS" if fails == 0 else f"FAIL ({fails})")
