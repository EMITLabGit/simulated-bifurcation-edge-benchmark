"""Correctness checks: Ising energy == ML cost + const; sphere decoder == brute-force ML; bit mapping round trip."""
import itertools, numpy as np
from mimo_ising import *
rng = np.random.default_rng(1)
for mod, Nt in (("qpsk", 3), ("16qam", 2)):
    d = gen_batch(200, Nt, Nt, mod, 8, rng)
    J, h, Q, b = to_ising(d)
    N = J.shape[1]
    # 1) energy identity: ||y-HTs||^2 = -s^T J s/2 ... : E_ising(s) = ml_cost(s) - ||y||^2 - tr(Q)
    s = rng.choice([-1.0, 1.0], size=(200, N))
    E = -0.5*np.einsum("bi,bij,bj->b", s, J, s) - np.einsum("bi,bi->b", h, s)
    const = (d["yr"]**2).sum(1) + np.einsum("bii->b", Q)
    assert np.allclose(E + const, ml_cost(d, s)), "energy identity"
    # 2) brute-force ML over all spin configs vs sphere decoder
    allS = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))
    Eall = -0.5*np.einsum("ki,bij,kj->bk", allS, J, allS) - h @ allS.T
    s_ml = allS[Eall.argmin(1)]
    xr_sd, capped, _ = sphere_decode(d)
    s_sd = xr_to_spins(xr_sd, mod)
    assert not capped.any()
    agree = (s_sd == s_ml).all(1).mean()
    assert agree == 1.0, agree
    # 3) bits round trip
    assert (spins_to_bits(s, mod) == xr_to_bits(spins_to_xr(s, mod), mod)).all()
    assert (xr_to_spins(spins_to_xr(s, mod), mod) == s).all()
    # 4) SB energy never below ML (sanity) and hits ML often on these tiny problems
    s_sb = sb_detect(J, h, K=100, dt=0.5, agents=4)
    Esb = -0.5*np.einsum("bi,bij,bj->b", s_sb, J, s_sb) - np.einsum("bi,bi->b", h, s_sb)
    assert (Esb >= Eall.min(1) - 1e-9).all()
    print(mod, f"N={N}: identity OK, SD==bruteforce ML on 200/200, SB hits ML energy {np.mean(np.isclose(Esb, Eall.min(1))):.2f}")
print("ALL MAPPING TESTS PASSED")
