"""Time to eta=0.90 (K=52, one agent): measured end to end on the Jetson GPU
(final_tts_eta.csv, median over 10 graphs, one timed solve each) and on the CPU in FP32
(tts_cpu_fp32 rerun of 2026-12-14, median over 10 graphs; summary CSV).
Usage: python3 -I fig_tts_measured.py final_tts_eta.csv tts_cpu_fp32_summary.csv out.pdf out_table.csv"""
import sys, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
meas, model, out, tab = sys.argv[1:5]
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})
t = pd.read_csv(meas); t = t[(t.steps == 52)]
g = t.groupby(['dtype', 'agents', 'N']).time_ms.median()
d = pd.read_csv(model)
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for dt, c, m in (('fp16', 'C0', 'o'), ('fp32', 'C1', 's'), ('fp64', 'C2', '^'), ('int8_rn', 'C3', 'D')):
    s = g.loc[(dt, 1)]
    lab = 'GPU ' + ('INT8 (rounded)' if dt == 'int8_rn' else dt.upper())
    ax.plot(s.index, s.values, '-', marker=m, ms=2.5, lw=0.9, color=c, label=lab)
s = d[(d.agents == 1) & (d.steps == 52)].sort_values('N')
ax.plot(s.N, s.median_ms, '--', marker='s', ms=2.5, lw=0.9, color='C1', mfc='none', label='CPU FP32')
ax.set_yscale('log'); ax.set_xlabel('Nodes N'); ax.set_ylabel(r'Time to $\eta=0.90$ (ms)')
ax.grid(alpha=0.25, lw=0.4, which='both'); ax.legend(fontsize=5.5, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(out)
w = g.unstack(['dtype', 'agents'])
w[('cpu_fp32', 1)] = d[(d.agents == 1) & (d.steps == 52)].set_index('N').median_ms
w.round(1).to_csv(tab); print(w.round(1).to_string())
