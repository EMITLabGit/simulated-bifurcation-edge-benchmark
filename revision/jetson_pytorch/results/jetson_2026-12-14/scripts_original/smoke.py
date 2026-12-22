import torch
from _common import *
R=refs(); print('oc3',oc3(),torch.__version__)
for n in SIZES:
    A=graph(n,6000); print(n,type(A),A.dtype,A.shape,A.sum()/2)
    At=torch.tensor(A,dtype=torch.float64)
    for name,dt in DTYPES.items():
        for K in (52,128):
            for ag in (1,32):
                solve(A,dt,K,ag); ts=[]
                for _ in range(5): sp,t=solve(A,dt,K,ag); ts.append(t)
                e,_=eta_of(sp,At,R[f'g{n}_50_6000']); print(n,name,K,ag,f'{sorted(ts)[2]*1e3:.2f}ms eta {e.mean():.3f} {e.max():.3f}',tuple(sp.shape))
import numba; print('numba',numba.__version__)
