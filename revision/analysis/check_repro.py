import torch, numpy as np, csv
from common import *
A = rudy_graph(['-rnd_graph',1000,50,6000], 'g1000_50_6000')
At = torch.tensor(A)
ref = {d['Name']: float(d['MAXCUT']) for d in csv.DictReader(open(SB_REPO+'/standard_ground_truths.csv'))}['g1000_50_6000']
print('edges', int(A.sum()/2), 'ref', ref)
for ag in (1, 32):
    sp, t = run_sb(A, 16, ag, seed=1)
    c = cuts(sp, At)
    print(ag, sp.shape, 'best eta %.3f mean eta %.3f acc %.2f t %.3f' % (eta(c.max().item(),A,ref), eta(c.mean().item(),A,ref), 100*c.max().item()/ref, t))
