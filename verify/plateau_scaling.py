import csv, numpy as np

# theoretical chance baseline: E[random cut] = E/2; E ~ d*N*(N-1)/2, d=0.5
gt = {}
with open('course_grain_ground_truths.csv') as f:
    for d in csv.DictReader(f):
        try:
            if d['Name'].endswith('_6000'):
                gt[int(d['# of Nodes'])] = float(d['MAXCUT'])
        except Exception:
            pass

print("N     E/2 / GT   empirical plateau (best-of-32, dt=0.5, deep region)   margin to 98%")
for n in [100, 500, 1000, 2000, 3000, 4500]:
    e2 = 0.5 * n * (n - 1) / 2 / 2
    ratio = 100 * e2 / gt[n] if n in gt else float('nan')
    plat = None
    try:
        rows = []
        with open(f'/mnt/user-data/uploads/MIMO/phase_all/phase_g{n}.csv') as f:
            for d in csv.DictReader(f):
                if abs(float(d['time_step']) - 0.5) < 1e-6:
                    rows.append((float(d['alpha']), float(d['beta']),
                                 float(d['mean_acc']), float(d['run_succ2'])))
        # deep under-driven region: beta well below 2*alpha AND succ2 == 0
        deep = [m for a, b, m, s in rows if b < 0.5 * a and s == 0.0]
        plat = np.mean(deep) if deep else float('nan')
    except FileNotFoundError:
        pass
    print("%4d   %6.2f%%    %6.2f%%    %+.2f pts" % (n, ratio, plat, 98 - plat))
