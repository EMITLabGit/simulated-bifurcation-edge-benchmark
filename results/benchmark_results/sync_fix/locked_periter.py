import sys, os, csv, time, threading, torch
WT=os.environ.get("SB_REPO", os.getcwd())  # run from the repository root, or set SB_REPO
os.chdir(WT); sys.path.insert(0, WT)
import maxcut
import src.simulated_bifurcation as sb

FREQ="/sys/class/devfreq/17000000.gpu/cur_freq"
samples=[]; stop=False
def sampler():
    while not stop:
        samples.append(int(open(FREQ).read())); time.sleep(0.02)

STEPS=300
SIZES=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
DTYPES=[("fp16",torch.float16),("fp32",torch.float32),("fp64",torch.float64),("int8",torch.int8)]
sb.set_env(time_step=0.5, self_coupling_coefficient=0.3, adjacency_coupling_coefficient=0.289, noise=False, zeta0=0.0)
w=csv.writer(open(sys.argv[1],"w",newline=""))
w.writerow(["dtype","N","ms_per_iter","gpu_clock_mhz_mean","gpu_clock_mhz_min"])
for name,dt in DTYPES:
    for n in SIZES:
        _n,_e,A=maxcut.import_maxcut(f"MAXCUT_datasets/Course_Grain/g{n}_50_6000.txt")
        sb.minimize(A,domain="spin",device="cuda",dtype=dt,agents=1,max_steps=30,verbose=False,early_stopping=False)
        best=None; clk=None
        for _ in range(2):
            samples.clear(); stop=False
            th=threading.Thread(target=sampler); th.start()
            t=sb.minimize(A,domain="spin",device="cuda",dtype=dt,agents=1,max_steps=STEPS,verbose=False,early_stopping=False)[2]
            stop=True; th.join()
            if best is None or t<best:
                best=t; clk=(sum(samples)/len(samples)/1e6, min(samples)/1e6)
        w.writerow([name,n,f"{best/STEPS*1000:.4f}",f"{clk[0]:.0f}",f"{clk[1]:.0f}"])
        print(f"{name} N={n}: {best/STEPS*1000:.3f} ms @ {clk[0]:.0f}MHz", flush=True)
print("PERITER-COMPLETE", flush=True)
