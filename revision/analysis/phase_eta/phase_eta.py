"""Re-score the public phase sweep (results/phase_all/phase_g*.csv) with eta.
eta = (C - W/2)/(Cref - W/2); W = round(p*N*(N-1)/2), p = 0.5; Cref from course_grain_ground_truths.csv (seed 6000).
Each CSV row stores mean/min accuracy of 32 trials (each best of 32 agents), so worst-trial eta is exact:
a point is reliable if every trial reaches eta >= 0.7 (min_acc converted).
Usage: python phase_eta.py PATH_TO_PUBLIC_REPO"""
import sys, numpy as np, pandas as pd
P = sys.argv[1].rstrip('/') + '/'
gt = pd.read_csv(P + 'course_grain_ground_truths.csv'); gt = gt[gt.Name.str.endswith('_50_6000')].set_index('# of Nodes')['MAXCUT']
TH = 0.7
for n in [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]:
    d = pd.read_csv(P + f'results/phase_all/phase_g{n}.csv'); C = gt[n]; h = round(0.5*n*(n-1)/2)/2
    d['eta_min'] = (d.min_acc/100*C - h)/(C - h); d['eta_mean'] = (d.mean_acc/100*C - h)/(C - h)
    share = {dt: round((g.eta_min >= TH).mean()*100, 1) for dt, g in d.groupby('time_step')}
    s = d[np.isclose(d.time_step, 0.5) & np.isclose(d.alpha, 0.05)]; b = s.beta[s.eta_min >= TH]
    print(n, 'eta of 2pct tol = %.3f' % (1 - 0.02*C/(C - h)), 'share', share, 'band %.2f-%.2f' % (b.min(), b.max()))
