import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import sys, torch; sys.path.insert(0,REV + '/analysis')
from common import *
torch.set_num_threads(1)
R=load_refs(); A=load(f"{GDIR}/g4500_50_6000.txt"); At=torch.tensor(A); r=R['g4500_50_6000']; e2=A.sum()/4
print('edges',int(A.sum()/2),'ref',r)
for k in (5,52):
    sp,_=run_sb(A,k,32,seed=4500*1000+k); c=cuts(sp,At); et=(c-e2)/(r-e2)
    print(k,'eta mean %.3f best %.3f frac within 2%% %.3f'%(et.mean(),et.max(),(c>=0.98*r).double().mean()))
