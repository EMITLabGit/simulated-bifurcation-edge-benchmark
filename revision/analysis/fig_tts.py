import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})
d = pd.read_csv('results/tts_model.csv')
fig, ax = plt.subplots(figsize=(3.5, 2.5))
sty = {('GPU','fp16'):('C0','-','o'),('GPU','fp32'):('C1','-','s'),('GPU','fp64'):('C2','-','^'),
       ('CPU','fp32'):('C1','--','s'),('CPU','fp64'):('C2','--','^')}
for (dev, dt), (c, ls, m) in sty.items():
    s = d[(d.dev == dev) & (d.dtype == dt)].sort_values('N')
    ax.plot(s.N, s.tts, ls=ls, marker=m, ms=2.5, lw=0.9, color=c, label=f'{dev} {dt.upper()}')
ax.set_yscale('log'); ax.set_xlabel('Nodes N'); ax.set_ylabel(r'Time to $\eta=0.90$ (ms)')
ax.grid(alpha=0.25, lw=0.4, which='both'); ax.legend(fontsize=6, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(FIGDIR + '/fig_tts_eta90.pdf')
g = d.pivot_table(index='N', columns=['dev','dtype'], values='tts')
diff = g[('CPU','fp32')] - g[('GPU','fp16')]; print(diff.round(1).to_dict())
