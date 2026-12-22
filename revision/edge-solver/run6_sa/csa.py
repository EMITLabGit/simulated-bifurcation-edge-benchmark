"""ctypes wrapper for sa6_c.c (libsa6.so). CSA(n, max_sweeps).run(A8, s0, sweeps, T0, T1, seed, order) -> (best_cut, best_spins, stats)."""
import ctypes, numpy as np, os
_lib = None
def lib(path=None):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("SA_LIB", "libsa6.so")))
        _lib.sa_c.restype = ctypes.c_int64
        _lib.sa_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                              ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return _lib
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
def schedule(n): T0 = 0.25 * np.sqrt(n); return T0, 0.1 * T0      # paper schedule (tuning-check: best of 20)
class CSA:
    """Preallocated buffers for size n and up to max_sweeps sweeps."""
    def __init__(self, n, max_sweeps):
        self.n = n; self.h = np.empty(n, np.int16); self.flog = np.empty(max_sweeps * n, np.int32)
        self.stats = np.zeros(2, np.int64); self.max_sweeps = max_sweeps; self.s = np.empty(n, np.int32)
    def run(self, A8, s0, sweeps, T0, T1, seed, order=1):
        """order 1 = sequential sweeps (default, faster to a given eta), 0 = random-site (heuristics.sa)."""
        assert sweeps <= self.max_sweeps and A8.dtype == np.int8 and A8.flags.c_contiguous
        s = self.s; s[:] = s0
        best = lib().sa_c(P(A8), self.n, P(s), sweeps, T0, T1, seed, int(order), P(self.h), P(self.flog), P(self.stats))
        return best, s.copy(), self.stats.copy()
