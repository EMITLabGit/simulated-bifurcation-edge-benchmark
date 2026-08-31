import numpy as np, torch, maxcut
import src.simulated_bifurcation as sb
GT = 130959.0
_n,_e,A = maxcut.import_maxcut("MAXCUT_datasets/Course_Grain/g1000_50_6000.txt")
At = torch.tensor(A, dtype=torch.float32); sumA = float(A.sum())
R, M = 32, 32
for beta in [0.52, 0.62, 0.70, 0.85, 1.0]:
    sb.set_env(time_step=0.5, self_coupling_coefficient=0.3,
               adjacency_coupling_coefficient=beta, noise=False, zeta0=0.0)
    s,_v,_nb = sb.minimize(A, domain="spin", device="cpu", dtype=torch.float32,
                           agents=R*M, max_steps=30, mode="ballistic",
                           best_only=False, verbose=False, early_stopping=False)
    St = s.to(At.dtype).t(); cut = (sumA - ((At@St)*St).sum(dim=0))/4.0
    rb = cut.reshape(M,R).max(dim=1).values.numpy()
    acc = 100*rb/GT
    print("beta=%.2f  mean=%.2f min=%.2f  succ2=%.2f  succ1.5=%.2f  succ1=%.2f"
          % (beta, acc.mean(), acc.min(), np.mean(acc>=98), np.mean(acc>=98.5), np.mean(acc>=99)))
