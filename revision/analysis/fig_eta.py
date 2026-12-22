import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})
d = pd.read_csv('results/eta_ladder_fp32.csv')
g = d.groupby(['N', 'steps'])[['eta_mean', 'eta_max']].mean().reset_index()
Ns = sorted(g.N.unique()); cm = plt.cm.viridis(np.linspace(0, 0.9, len(Ns)))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for c, n in zip(cm, Ns):
    s = g[g.N == n]
    ax[0].plot(s.steps, s.eta_mean, '-o', ms=2, lw=0.9, color=c, label=f'{n}')
    ax[1].plot(s.steps, s.eta_max, '-o', ms=2, lw=0.9, color=c)
for a, t in zip(ax, ['Single agent (mean of 32)', 'Best of 32 agents']):
    a.set_xscale('log'); a.set_xlabel('Iterations'); a.set_title(t, fontsize=8)
    a.axhline(0.9, color='k', lw=0.5, ls='--'); a.axhline(0.95, color='k', lw=0.5, ls=':')
    a.grid(alpha=0.25, lw=0.4)
ax[0].set_ylabel(r'Normalized excess cut $\eta$'); ax[0].set_ylim(0, 1.0)
ax[0].legend(title='N', fontsize=6, title_fontsize=6, ncol=2, loc='lower right', frameon=False)
fig.tight_layout(); fig.savefig(FIGDIR + '/fig_eta_vs_iters.pdf')
# iterations to targets
def k_at(s, col, tgt):
    s = s.sort_values('steps'); x = np.log(s.steps.values); y = s[col].values
    i = np.argmax(y >= tgt)
    if y[i] < tgt: return np.nan
    if i == 0: return s.steps.values[0]
    return float(np.exp(x[i-1] + (tgt - y[i-1]) * (x[i] - x[i-1]) / (y[i] - y[i-1])))
rows = []
for n in Ns:
    s = g[g.N == n]
    rows.append(dict(N=n, k90_single=k_at(s, 'eta_mean', .90), k95_single=k_at(s, 'eta_mean', .95),
                     k90_best=k_at(s, 'eta_max', .90), k95_best=k_at(s, 'eta_max', .95)))
k = pd.DataFrame(rows); k.to_csv('results/iters_to_eta.csv', index=False); print(k.round(1).to_string())
