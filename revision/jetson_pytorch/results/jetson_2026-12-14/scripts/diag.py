from _common import *
import statistics as S, time
A=graph(2000,6000); G='/sys/class/devfreq/17000000.gpu/cur_freq'
def st(l,v): s=sorted(v); print(f"{l:34} med {S.median(s):.2f} p95 {s[int(.95*len(s))]:.2f} max {s[-1]:.2f} gpu {open(G).read().strip()}",flush=True)
for rnd in range(2):
  for ag in (1,32):
    free_gpu()
    for _ in range(3): solve(A,torch.float32,52,ag)
    st(f"full rebuild ag={ag}",[solve(A,torch.float32,52,ag)[1]*1e3 for _ in range(60)])
    free_gpu(); m=sb.build_model(A.astype("float64"),dtype=torch.float32,device="cuda"); I=m.to_ising("spin")
    f=lambda: I.minimize(agents=ag,max_steps=52,verbose=False,early_stopping=False)[1]*1e3
    for _ in range(3): f()
    st(f"reuse, no gap ag={ag}",[f() for _ in range(200)])
    v=[]
    for _ in range(60): time.sleep(.35); v.append(f())
    st(f"reuse, 0.35s gap ag={ag}",v)
    del m,I
