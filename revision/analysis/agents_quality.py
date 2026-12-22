"""Best-of-B quality at the K=52 budget vs ensemble size, up to the FP16 free batch.
FP32 on CPU; one run of Bmax agents per graph, best-of-B estimated by averaging the max over
random disjoint subsets of size B."""
import sys, csv, numpy as np, torch
from common import *
torch.set_num_threads(1)
BFREE = {100: 7168, 500: 1280, 1000: 608, 2000: 224, 3000: 96}
R = load_refs(); rng = np.random.default_rng(0)
w = csv.writer(open("results/agents_quality.csv", "w", newline=""))
w.writerow(["N", "seed", "B", "eta_best_mean", "p_eta_ge_0.95"])
for n, bmax in BFREE.items():
    for s in range(6000, 6003):
        name = f"g{n}_50_{s}"; A = load(f"{GDIR}/{name}.txt"); At = torch.tensor(A); W2 = A.sum() / 4
        Bt = min(bmax, 2048)
        sp, _ = run_sb(A, 52, Bt, seed=s)
        et = ((cuts(sp, At) - W2) / (R[name] - W2)).numpy()
        for B in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
            if B > Bt: break
            reps = max(1, min(64, Bt // B)); perm = rng.permutation(Bt)[: reps * B].reshape(reps, B)
            m = et[perm].max(1)
            w.writerow([n, s, B, f"{m.mean():.4f}", f"{(m >= 0.95).mean():.3f}"])
        print(name, flush=True)
