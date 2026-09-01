import sys, os, csv, torch
WT=os.environ.get("SB_REPO", os.getcwd())  # run from the repository root, or set SB_REPO
os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb

outp=sys.argv[1]
sb.set_env(time_step=0.4, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=1.0, noise=False, zeta0=0.0)
def oc(): return int(open("/sys/class/hwmon/hwmon2/oc3_event_cnt").read())
STEPS=300
AGENTS=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096]
w=csv.writer(open(outp,"w",newline=""))
w.writerow(["N","agents","steps","ms_per_iter","ms_per_iter_per_agent","oc3"])
for n in [100,1000]:
    _n,_e,A = maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
    for a in AGENTS:
        try:
            sb.minimize(A, domain="spin", device="cuda", dtype=torch.float16, agents=a, max_steps=30, verbose=False, early_stopping=False)
            t=min(sb.minimize(A, domain="spin", device="cuda", dtype=torch.float16, agents=a,
                              max_steps=STEPS, verbose=False, early_stopping=False)[2] for _ in range(2))
        except RuntimeError as e:
            print(f"N={n} a={a}: OOM/err ({str(e)[:60]})", flush=True); break
        ms=t/STEPS*1000
        w.writerow([n,a,STEPS,f"{ms:.4f}",f"{ms/a:.5f}",oc()])
        print(f"N={n} a={a}: {ms:.3f} ms/iter ({ms/a*1000:.1f} us/agent)", flush=True)
print("COMPLETE", flush=True)
