"""ctypes wrapper for sa_gpu.cu (libsa_gpu.so)."""
import ctypes, os, numpy as np
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_g = None
def lib():
    global _g
    if _g is None:
        _g = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsa_gpu.so"))
        _g.sa_gpu_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    return _g
def run(A8s, s0, sweeps, T0, T1, seeds, threads=128, reps=3, share=False, order=1):
    """A8s: (P,n,n) int8; s0 (B,n) int32; seeds (B,) uint64. Returns best cuts (B,), best spins (B,n) int8, stats (B,2), ms[reps]."""
    A8s = np.ascontiguousarray(A8s, np.int8); Pn = A8s.shape[0]; n = A8s.shape[-1]
    s0 = np.ascontiguousarray(s0, np.int32); B = s0.shape[0]; seeds = np.ascontiguousarray(seeds, np.uint64)
    out = np.zeros(B, np.int64); bests = np.zeros((B, n), np.int8); stats = np.zeros((B, 2), np.int64); ms = np.zeros(reps, np.float32)
    rc = lib().sa_gpu_run(P(A8s), Pn, n, P(s0), B, int(sweeps), float(T0), float(T1), int(order), P(seeds), P(out), P(bests), P(stats),
                          int(threads), int(reps), P(ms), int(share))
    if rc: raise RuntimeError(f"sa_gpu_run rc={rc}")
    return out, bests, stats, ms
