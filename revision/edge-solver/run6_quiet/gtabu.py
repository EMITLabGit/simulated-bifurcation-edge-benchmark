import ctypes, os, numpy as np
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_g = None
def lib():
    global _g
    if _g is None:
        _g = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libtabu_gpu.so"))
    return _g
def run(A8s, s0, moves, tenure, trand, cps, threads=256, reps=3, share=False):
    """A8s: (P,n,n) int8 contiguous; s0 (B,n) int32; trand (B,moves) int32. Returns out (B,ncp), bests (B,n), ms[reps]."""
    A8s = np.ascontiguousarray(A8s, np.int8); Pn = A8s.shape[0]; n = A8s.shape[-1]
    s0 = np.ascontiguousarray(s0, np.int32); B = s0.shape[0]; trand = np.ascontiguousarray(trand, np.int32)
    cps = np.ascontiguousarray(cps, np.int64); out = np.zeros((B, len(cps)), np.int64); bests = np.zeros((B, n), np.int8)
    ms = np.zeros(reps, np.float32)
    rc = lib().tabu_gpu_run(P(A8s), Pn, n, P(s0), B, int(moves), int(tenure), P(trand), P(cps), len(cps), P(out), P(bests),
                            int(threads), int(reps), P(ms), int(share))
    if rc: raise RuntimeError(f"tabu_gpu_run rc={rc}")
    return out, bests, ms
