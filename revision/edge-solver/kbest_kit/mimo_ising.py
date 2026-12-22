"""MIMO detection as an Ising problem + batched simulated-bifurcation (SB) detector and baselines.

Model (complex):   y = H x + n,  H_ij ~ CN(0,1),  E|x_i|^2 = 1,  n ~ CN(0, sigma^2 I)
SNR (per receive antenna, linear) = Nt / sigma^2.
Real form:         yr = Hr xr + nr,  Hr = [[Re H, -Im H], [Im H, Re H]],  dims 2Nr x 2Nt.

Spin mapping (Gray-labelled constellations):
  QPSK : xr = s / sqrt(2)                         s in {+-1}^(2Nt)         N = 2Nt spins
  16QAM: xr = (2 s1 + s2) / sqrt(10)               s = [s1; s2]             N = 4Nt spins
So xr = T s with T = c*[I] or c*[2I, I].
ML:  min_s ||yr - Hr T s||^2 = s^T Q s - 2 b^T s + const,  Q = (Hr T)^T (Hr T),  b = (Hr T)^T yr.
Ising (minimise E = -1/2 s^T J s - h^T s):  J = -2 offdiag(Q),  h = 2 b.
"""
import numpy as np
import numba as nb

# ---------------------------------------------------------------- channel / mapping
def gen_batch(B, Nt, Nr, mod, snr_db, rng):
    """Returns dict with Hr (B,2Nr,2Nt), yr (B,2Nr), bits (B,nbits), s_true (B,N), sigma2."""
    H = (rng.standard_normal((B, Nr, Nt)) + 1j * rng.standard_normal((B, Nr, Nt))) / np.sqrt(2)
    N = 2 * Nt if mod == "qpsk" else 4 * Nt
    s = rng.choice([-1.0, 1.0], size=(B, N))
    xr = spins_to_xr(s, mod)
    x = xr[:, :Nt] + 1j * xr[:, Nt:]
    sigma2 = Nt / (10 ** (snr_db / 10))
    n = np.sqrt(sigma2 / 2) * (rng.standard_normal((B, Nr)) + 1j * rng.standard_normal((B, Nr)))
    y = np.einsum("bij,bj->bi", H, x) + n
    Hr = np.block([[H.real, -H.imag], [H.imag, H.real]])
    yr = np.concatenate([y.real, y.imag], axis=1)
    return dict(Hr=Hr, yr=yr, s=s, sigma2=sigma2, mod=mod, Nt=Nt, Nr=Nr)

def tmat(Nt, mod):
    if mod == "qpsk":
        return np.eye(2 * Nt) / np.sqrt(2)
    return np.hstack([2 * np.eye(2 * Nt), np.eye(2 * Nt)]) / np.sqrt(10)

def spins_to_xr(s, mod):
    if mod == "qpsk":
        return s / np.sqrt(2)
    M = s.shape[1] // 2
    return (2 * s[:, :M] + s[:, M:]) / np.sqrt(10)

def xr_to_bits(xr, mod):
    """Hard Gray-bit decision per real dimension (works for any real estimate)."""
    if mod == "qpsk":
        return (xr > 0).astype(np.int8)
    lvl = xr * np.sqrt(10)
    b0 = (lvl > 0)
    b1 = (np.abs(lvl) < 2)
    return np.concatenate([b0, b1], axis=1).astype(np.int8)

def spins_to_bits(s, mod):
    return xr_to_bits(spins_to_xr(s, mod), mod)

def to_ising(d, reg=0.0, xref=None):
    """J (B,N,N) with zero diagonal, h (B,N), plus Q, b.
    reg>0: regularised ML (Zhang & Zheng 2022 style)  min ||yr-HrTs||^2 + reg*sigma2*||Ts - xref||^2,
    xref = MMSE estimate.  Same Ising form, so the GPU kernel is unchanged."""
    T = tmat(d["Nt"], d["mod"])
    HT = d["Hr"] @ T
    Q = np.transpose(HT, (0, 2, 1)) @ HT
    b = np.einsum("bji,bj->bi", HT, d["yr"])
    if reg > 0:
        lam = reg * d["sigma2"]
        Q = Q + lam * (T.T @ T)[None]
        b = b + lam * (xref @ T)
    J = -2 * Q.copy()
    idx = np.arange(J.shape[1]); J[:, idx, idx] = 0
    h = 2 * b
    return J, h, Q, b

def ml_cost(d, s):
    """||yr - Hr T s||^2 per batch element."""
    r = d["yr"] - np.einsum("bij,bj->bi", d["Hr"], spins_to_xr(s, d["mod"]))
    return (r ** 2).sum(1)

# ---------------------------------------------------------------- linear baselines
# Real-valued MMSE: (Hr^T Hr + (sigma_r^2/E_r) I)^-1 Hr^T yr, sigma_r^2 = sigma2/2, E_r = 1/2 -> regulariser sigma2.
def mmse_detect(d):
    Hr, yr = d["Hr"], d["yr"]
    G = np.transpose(Hr, (0, 2, 1)) @ Hr + d["sigma2"] * np.eye(Hr.shape[2])
    return np.linalg.solve(G, np.einsum("bji,bj->bi", Hr, yr)[..., None])[..., 0]

def zf_detect(d):
    Hr, yr = d["Hr"], d["yr"]
    G = np.transpose(Hr, (0, 2, 1)) @ Hr
    return np.linalg.solve(G, np.einsum("bji,bj->bi", Hr, yr)[..., None])[..., 0]

def xr_to_spins(xr, mod):
    """Nearest constellation point -> spins."""
    if mod == "qpsk":
        return np.where(xr >= 0, 1.0, -1.0)
    lvl = np.clip(np.round((xr * np.sqrt(10) + 3) / 2) * 2 - 3, -3, 3)
    s1 = np.where(lvl > 0, 1.0, -1.0)
    s2 = lvl - 2 * s1
    return np.concatenate([s1, s2], axis=1)

# ---------------------------------------------------------------- sphere decoder (exact ML with node cap)
@nb.njit(cache=True)
def _sd_one(R, z, alph, max_nodes):
    n = R.shape[0]; A = alph.shape[0]
    x = np.zeros(n); best = np.zeros(n); best_d = 1e300
    order = np.zeros((n, A), dtype=np.int64); pos = np.zeros(n, dtype=np.int64)
    pd = np.zeros(n + 1)  # partial distance above level k
    k = n - 1; nodes = 0; capped = False
    # set up candidates at level k
    while True:
        # (re)compute order at level k when entering
        if pos[k] == 0:
            c = z[k]
            for j in range(k + 1, n):
                c -= R[k, j] * x[j]
            c /= R[k, k]
            dist = np.empty(A)
            for a in range(A):
                dist[a] = abs(alph[a] - c)
            order[k] = np.argsort(dist)
        if pos[k] >= A:
            pos[k] = 0; k += 1
            if k == n:
                break
            continue
        a = order[k, pos[k]]; pos[k] += 1
        x[k] = alph[a]
        r = z[k]
        for j in range(k, n):
            r -= R[k, j] * x[j]
        dk = pd[k + 1] + r * r
        nodes += 1
        if dk >= best_d:
            # candidates sorted by |alph-c| -> later ones are worse: backtrack
            pos[k] = 0; k += 1
            if k == n:
                break
            continue
        if k == 0:
            best_d = dk; best[:] = x
            continue
        pd[k] = dk; k -= 1
        if nodes > max_nodes:
            capped = True
            break
    if capped and best_d == 1e300:
        best[:] = x  # should not happen: first descent always reaches a leaf
    return best, best_d, nodes, capped

def sphere_decode(d, max_nodes=2_000_000):
    """Exact ML on the real model (per-dimension PAM alphabet). Returns xr_hat, capped flags."""
    mod = d["mod"]
    alph = np.array([-1.0, 1.0]) / np.sqrt(2) if mod == "qpsk" else np.array([-3.0, -1, 1, 3]) / np.sqrt(10)
    B = d["Hr"].shape[0]; out = np.zeros((B, d["Hr"].shape[2])); capped = np.zeros(B, bool); nodes = np.zeros(B)
    for i in range(B):
        Q, R = np.linalg.qr(d["Hr"][i])
        z = Q.T @ d["yr"][i]
        out[i], _, nodes[i], capped[i] = _sd_one(R, z, alph, max_nodes)
    return out, capped, nodes

# ---------------------------------------------------------------- simulated bifurcation (batched, float32)
def sb_params(J):
    """c0 = 0.5 / (sqrt(N) * rms offdiag J)   (Goto et al. 2021 convention), per problem."""
    N = J.shape[1]
    rms = np.sqrt((J ** 2).sum((1, 2)) / (N * (N - 1)))
    return (0.5 / (np.sqrt(N) * rms)).astype(np.float32)

def sb_core(Jc, hc, x, yv, K, dt, variant="b", field="const"):
    """Deterministic SB loop on pre-scaled float32 inputs. Jc (B,N,N), hc (B,N), x/yv (B,A,N).
    This is exactly what sb_mimo.cu computes (bSB, const field), up to float summation order."""
    dt = np.float32(dt); x = x.astype(np.float32).copy(); yv = yv.astype(np.float32).copy()
    for k in range(K):
        a = np.float32(k) / np.float32(K)
        src = np.sign(x) if variant == "d" else x
        f = np.einsum("bij,baj->bai", Jc, src)
        fh = hc[:, None, :] * (np.float32(np.sqrt(a)) if field == "ramp" else np.float32(1))
        yv = yv + dt * (-(np.float32(1) - a) * x + f + fh)
        x = x + dt * yv
        m = np.abs(x) > 1
        x = np.where(m, np.sign(x), x).astype(np.float32); yv = np.where(m, np.float32(0), yv).astype(np.float32)
    return x

def sb_scale(J, h):
    c0 = sb_params(J)[:, None, None]
    return (J * c0).astype(np.float32), (h * c0[..., 0]).astype(np.float32)

def sb_init(B, agents, N, init_amp=0.1, x0=None, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-init_amp, init_amp, (B, agents, N)).astype(np.float32)
    if x0 is not None:
        x = x + x0[:, None, :].astype(np.float32)
    yv = rng.uniform(-init_amp, init_amp, (B, agents, N)).astype(np.float32)
    return x, yv

def sb_detect(J, h, K=50, dt=1.0, variant="b", field="const", agents=1, x0=None, seed=0, init_amp=0.1):
    """Batched SB (Goto et al. 2021), a0=1, a(t)=k/K, c0=0.5/(sqrt(N) rms(J)).
    variant 'b' ballistic / 'd' discrete; field 'const' (c0*h) or 'ramp' (c0*h*sqrt(a)).
    With agents>1 returns the lowest-Ising-energy agent."""
    B, N, _ = J.shape
    Jc, hc = sb_scale(J, h)
    x, yv = sb_init(B, agents, N, init_amp, x0, seed)
    x = sb_core(Jc, hc, x, yv, K, dt, variant, field)
    s = np.where(x >= 0, 1.0, -1.0)
    E = -0.5 * np.einsum("bai,bij,baj->ba", s, J, s) - np.einsum("bi,bai->ba", h, s)
    return s[np.arange(B), E.argmin(1)]

def gen_grouped(ngroups, G, Nt, Nr, mod, snr_db, rng):
    """Block fading: one H per group (e.g. a PRB x slot: 12 subcarriers x 12 data symbols = 144 REs),
    G independent symbol/noise draws per H.  Returns the same dict as gen_batch with B = ngroups*G."""
    H = (rng.standard_normal((ngroups, Nr, Nt)) + 1j * rng.standard_normal((ngroups, Nr, Nt))) / np.sqrt(2)
    H = np.repeat(H, G, axis=0); B = ngroups * G
    N = 2 * Nt if mod == "qpsk" else 4 * Nt
    s = rng.choice([-1.0, 1.0], size=(B, N)); xr = spins_to_xr(s, mod); x = xr[:, :Nt] + 1j * xr[:, Nt:]
    sigma2 = Nt / (10 ** (snr_db / 10))
    n = np.sqrt(sigma2 / 2) * (rng.standard_normal((B, Nr)) + 1j * rng.standard_normal((B, Nr)))
    y = np.einsum("bij,bj->bi", H, x) + n
    Hr = np.block([[H.real, -H.imag], [H.imag, H.real]]); yr = np.concatenate([y.real, y.imag], axis=1)
    return dict(Hr=Hr, yr=yr, s=s, sigma2=sigma2, mod=mod, Nt=Nt, Nr=Nr)
