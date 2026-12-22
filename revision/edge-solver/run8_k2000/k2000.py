"""K2000 instance: load, validate, cut. The standard K2000 (Inagaki et al., Science 2016) is MAXCUT on the
complete graph with 2000 nodes and edge weights +-1; best-known cut 33,337; the usual target is cut >= 33,000
(about 99% of best) reached with 99% probability (TTS99).
Formats: rudy/G-set text ("n m" then "i j w", 1-indexed) or a dense .npy matrix. NEGATE=1 flips every weight
(for a file that stores Ising couplings J = -w instead of cut weights)."""
import os, hashlib, numpy as np
BEST_KNOWN = int(os.environ.get("K2000_BEST", "33337"))
TARGET = int(os.environ.get("K2000_TARGET", "33000"))
def load(path):
    if path.endswith(".npy"):
        A = np.load(path).astype(np.int64)
    else:
        with open(path) as f:
            n, m = map(int, f.readline().split()); d = np.loadtxt(f, ndmin=2, dtype=np.int64)
        assert len(d) == m, f"header says {m} edges, file has {len(d)}"
        A = np.zeros((n, n), np.int64); i = d[:, 0] - 1; j = d[:, 1] - 1
        A[i, j] = d[:, 2]; A[j, i] = d[:, 2]
    if os.environ.get("NEGATE"): A = -A
    return A.astype(np.int8)
def validate(A):
    """Returns (ok, info dict). K2000 must be 2000x2000, symmetric, zero diagonal, every off-diagonal weight +-1."""
    n = A.shape[0]; off = ~np.eye(n, dtype=bool)
    info = dict(n=n, symmetric=bool((A == A.T).all()), zero_diag=bool((np.diag(A) == 0).all()),
                all_pm1=bool(np.isin(A[off], (-1, 1)).all()), W=int(np.triu(A, 1).astype(np.int64).sum()),
                sha256=hashlib.sha256(np.ascontiguousarray(A, np.int8).tobytes()).hexdigest()[:16])
    ok = info["symmetric"] and info["zero_diag"] and (os.environ.get("ANY_INSTANCE") or (n == 2000 and info["all_pm1"]))
    return bool(ok), info
def cut(A, s):
    """Independent recount: sum of w_ij over edges whose ends differ (int64, no shortcuts)."""
    s = np.asarray(s).reshape(-1); i, j = np.nonzero(np.triu(np.ones_like(A, dtype=bool), 1))
    d = s[i] != s[j]; return int(A[i[d], j[d]].astype(np.int64).sum())
def rand_spins(n, seed): return np.where(np.random.default_rng(seed).random(n) < .5, -1, 1).astype(np.int32)
