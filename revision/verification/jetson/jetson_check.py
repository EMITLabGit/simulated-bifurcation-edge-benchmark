"""Jetson-only check of the two CUDA kernels against plain references (numpy only, no project code in the references).
Usage (on the Jetson):  python3 jetson_check.py ~/edge_kit/run5c
Prints one PASS/FAIL line per test."""
import sys, os, numpy as np
KIT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/edge_kit/run5c"); sys.path.insert(0, KIT)
from common import graph            # loads the paper's graphs from the Jetson's cache
import sbf, gtabu

def cut_value(A, s):                 # count edges whose ends have different spins
    iu = np.triu_indices(A.shape[0], 1); return int((A[iu] * (s[iu[0]] != s[iu[1]])).sum())

def ref_sb(A, x, y, K, variant, dt=0.4, alpha=0.3, a0=1.0):
    A = A.astype(np.float64); N = A.shape[0]; J = -A; sc = 0.5 * np.sqrt(N - 1) / np.sqrt((J * J).sum())
    x = x.astype(np.float64); y = y.astype(np.float64)
    for k in range(K):
        st = alpha if variant == "cc" else a0 - a0 * k / K
        y = y + dt * (-st * x + sc * (J @ x)); x = x + dt * (1.0 if variant == "cc" else a0) * y
        o = np.abs(x) > 1; y[o] = 0; x[o] = np.sign(x[o])
    return np.where(x >= 0, 1, -1)

def urand(seed, idx):                # same hash as sb_fused.cu, in uint32 arithmetic
    M = np.uint64(0xFFFFFFFF); idx = idx.astype(np.uint64); seed = np.uint64(seed)
    h = ((idx * np.uint64(0x9E3779B1)) & M) ^ ((seed * np.uint64(0x85EBCA77) + np.uint64(0x165667B1)) & M)
    h ^= h >> np.uint64(16); h = (h * np.uint64(0x7feb352d)) & M; h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x846ca68b)) & M; h ^= h >> np.uint64(16)
    return (h >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)

def ref_tabu(A, s0, moves, tenure, trand):
    A = A.astype(np.int64); s = s0.astype(np.int64).copy(); h = A @ s
    cut = (A.sum() - h @ s) // 4; best = cut; until = np.zeros(len(s), np.int64)
    for m in range(moves):
        d = s * h; ok = (until <= m) | (cut + d > best); i = int(np.argmax(np.where(ok, d, -10**9)))
        h -= 2 * s[i] * A[i]; cut += d[i]; s[i] = -s[i]; until[i] = m + tenure + trand[m]; best = max(best, cut)
    return best

for N in (100, 1000, 2000):
    A = graph(N, 6000)
    for mode in (1, 8):
        for variant, K in (("cc", 52), ("bsb", 208)):
            seed = 11; F = sbf.Fused(A, mode); _, sp, _, _ = F.run(K=K, variant=variant, seed=seed, reps=1)
            g = np.arange(N); x0 = 2 * urand(seed, 2 * g) - 1; y0 = 2 * urand(seed, 2 * g + 1) - 1
            r = ref_sb(A, x0, y0, K, variant); s = sp[0].astype(int)
            agree = (s == r).mean(); ck, cr = cut_value(A, s), cut_value(A, r)
            ok = agree >= 0.99 and abs(ck - cr) <= 0.001 * cr
            print(f"{'PASS' if ok else 'FAIL'} fused SB N={N} mode={'1-bit' if mode == 1 else 'int8'} {variant} K={K}: "
                  f"spins same as reference {agree*100:.2f}%, cut kernel {ck} vs reference {cr}", flush=True)
    rng = np.random.default_rng(5); moves = 4 * N; ten = max(10, N // 20); B = 4
    s0 = np.where(rng.random((B, N)) < .5, -1, 1).astype(np.int32); tr = rng.integers(0, 10, (B, moves)).astype(np.int32)
    out, bests, _ = gtabu.run(A[None].astype(np.int8), s0, moves, ten, tr, np.array([moves], np.int64), reps=1, share=True)
    for b in range(B):
        rb = ref_tabu(A, s0[b], moves, ten, tr[b]); kb = int(out[b, 0]); cb = cut_value(A, bests[b].astype(int))
        print(f"{'PASS' if kb == rb == cb else 'FAIL'} GPU tabu N={N} chain {b}: kernel best {kb}, reference {rb}, recount of kernel spins {cb}", flush=True)
