from _common import *
R=refs(); gs=[graph(4500,s) for s in (6000,6001)]; A=gs[0]; At=torch.tensor(A,dtype=torch.float64)
for name,dt in DTYPES.items():
    free_gpu(); torch.cuda.reset_peak_memory_stats()
    for K in (52,128):
        for ag in (1,32):
            solve(A,dt,K,ag); sp,t=solve(A,dt,K,ag); e,_=eta_of(sp,At,R['g4500_50_6000'])
            print(name,K,ag,f'{t*1e3:.1f}ms(unlocked) eta {e.mean():.3f} {e.max():.3f}',f'peak {torch.cuda.max_memory_allocated()/1e9:.2f} reserved {torch.cuda.memory_reserved()/1e9:.2f} GB',flush=True)
print('OK')
