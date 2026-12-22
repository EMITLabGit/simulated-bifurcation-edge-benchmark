"""Plain reference SB, written from the equations only (J = -A for MaxCut).
cc : y <- y + dt*(-alpha*x + beta*·J x);  x <- x + dt*y
bsb: y <- y + dt*(-(a0 - a0*k/K)*x + c0·J x);  x <- x + dt*a0*y
dsb: same as bsb with J sign(x).
walls: if |x| > 1 then x <- sign(x), y <- 0.   scale = 0.5*sqrt(N-1)/||J||_F  (beta=1)."""
import numpy as np
def sb(A, x, y, K, variant='cc', dt=0.4, alpha=0.3, a0=1.0):
    A = A.astype(np.float64); x = x.astype(np.float64).copy(); y = y.astype(np.float64).copy()
    N = A.shape[0]; J = -A; scale = 0.5 * np.sqrt(N - 1) / np.sqrt((J * J).sum())
    for k in range(K):
        self_c = alpha if variant == 'cc' else a0 - a0 * k / K
        act = np.sign(x) if variant == 'dsb' else x   # dSB couples through sign(x)
        y = y + dt * (-self_c * x + scale * (J @ act))
        x = x + dt * (1.0 if variant == 'cc' else a0) * y
        out = np.abs(x) > 1; y[out] = 0.0; x[out] = np.sign(x[out])
    return np.where(x >= 0, 1, -1)
