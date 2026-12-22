"""Where does the paper's SB setting (0.3, 1.0, 0.4, K = 52) break as density rises? Reference: SA 256 sweeps."""
import sys; from density import *
print("N,p,mean_degree,predicted_beta_max,predicted_beta_min,SB_eta,SA256_eta=1")
for n, ps in ((1000, (.5, .9, .95)), (3000, (.75, .8, .85, .9)), (4500, (.5, .52, .54, .56, .58, .6))):
    for p in ps:
        J = make("01", p, n, 77); h = np.zeros(n); lo, hi = lam(J); T0 = .5 * sigma(J) * n ** .5
        ref = gain(J, h, sa(J, h, spins(n, 1), 256, T0, .1 * T0, 1)[1]); g = gain(J, h, sb(J, h, 52, .4, 16, 3, "cc")) / ref
        print(n, p, round(p * n), f"{(4 / .16 - .3) / lo:.3f}", f"{.3 / hi:.3f}", f"{g.mean():.3f}", sep=",", flush=True)
