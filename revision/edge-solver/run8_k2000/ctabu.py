import ctypes, numpy as np, os
_lib = None
def lib(path=None):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("TABU_LIB", "libtabu.so")))
        _lib.tabu_c.restype = ctypes.c_int64
    return _lib
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
class CTabu:
    """Preallocated buffers for size n; run(A8, s0, moves, tenure, seed, checkpoints)."""
    def __init__(self, n, max_moves):
        self.n = n; self.h = np.empty(n, np.int32); self.u = np.empty(n, np.int32); self.b = np.empty(n, np.int32)
        self.max_moves = max_moves
    def trand(self, seed, moves):
        return np.random.default_rng(seed).integers(0, 10, moves).astype(np.int32)
    def run(self, A8, s0, moves, tenure, trand, cps):
        s = np.ascontiguousarray(s0, dtype=np.int32).copy(); out = np.empty(len(cps), np.int64)
        best = lib().tabu_c(P(A8), self.n, P(s), moves, tenure, P(trand), P(cps), len(cps), P(out), P(self.h), P(self.u), P(self.b))
        return best, out, s
