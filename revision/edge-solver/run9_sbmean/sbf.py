"""ctypes wrapper for sb_fused.cu (libsbf.so)."""
import ctypes, os, numpy as np
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_l = None
def lib():
    global _l
    if _l is None:
        _l = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsbf.so"))
        _l.sbf_run.argtypes = [ctypes.c_int] * 5 + [ctypes.c_float] * 3 + [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_double] + [ctypes.c_void_p] * 4
        _l.sbf_load.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _l.sbf_pack_ms.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]; _l.sbf_pack_ms.restype = ctypes.c_float
    return _l
def pack(A):
    """(..., N, N) 0/1 -> (..., N, NW) uint32, bit b of word w = column 32w+b."""
    A = np.asarray(A, np.uint8); N = A.shape[-1]; NW = (N + 31) // 32
    pad = np.zeros(A.shape[:-1] + (NW * 32,), np.uint8); pad[..., :N] = A
    return np.ascontiguousarray(np.packbits(pad, axis=-1, bitorder="little").view("<u4"))
def i8(A):
    A = np.asarray(A, np.int8); N = A.shape[-1]; Np = (N + 3) // 4 * 4
    out = np.zeros(A.shape[:-1] + (Np,), np.int8); out[..., :N] = A; return np.ascontiguousarray(out)
class Fused:
    def __init__(self, As, mode):
        """As: (P,N,N) or (N,N) 0/1 matrices; mode 1 = bit-packed, 8 = int8."""
        As = np.asarray(As)
        if As.ndim == 2: As = As[None]
        self.P, self.N, self.mode = As.shape[0], As.shape[-1], mode
        M = pack(As) if mode == 1 else i8(As)
        rc = lib().sbf_load(P_(M), mode, self.P, self.N)
        if rc: raise RuntimeError(f"sbf_load rc={rc}")
    def run(self, K=52, variant="cc", dt=0.4, alpha=0.3, a0=1.0, seed=1, threads=512, reps=5, sustain=0.0, spins=True):
        ms = np.zeros(max(reps, 1), np.float32); sp = np.zeros((self.P, self.N), np.int8) if spins else None
        nrun = ctypes.c_int(0); grid = ctypes.c_int(0)
        rc = lib().sbf_run(self.mode, self.P, self.N, K, {"cc": 0, "bsb": 1, "bsbm": 2}[variant], dt, alpha, a0, seed, threads, reps,
                           sustain, P_(ms), P_(sp) if spins else None, ctypes.byref(nrun), ctypes.byref(grid))
        if rc: raise RuntimeError(f"sbf_run rc={rc}")
        return ms[:reps], sp, nrun.value, grid.value
def pack_ms(A, reps=20):
    A = np.ascontiguousarray(A, np.uint8); return lib().sbf_pack_ms(P_(A), A.shape[0], reps)
def cut(A, s):
    """A (N,N) 0/1, s (..., N) +-1 -> cut values."""
    A = A.astype(np.int64); s = s.astype(np.int64)
    return (A.sum() - np.einsum("...i,ij,...j->...", s, A, s)) // 4
