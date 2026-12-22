"""Time to eta target, derived from the paper's Jetson measurements:
TTS(N) = t_setup(N) + K * t_iter(N); t_iter from the locked per-iteration sweeps,
t_setup = median(direct end-to-end time) - steps * t_iter from the same runs."""
import os as _os; HERE = _os.path.dirname(_os.path.abspath(__file__)); REV = HERE[:HERE.rfind(_os.sep + 'revision') + len('revision') + 1]; SB_REPO = _os.environ.get('SB_REPO', _os.path.dirname(REV)); GRAPHS = _os.environ.get('GDIR', _os.path.join(SB_REPO, 'graphs')); GRAPHS_GEN = GRAPHS + '_gen'; RUDY_BIN = _os.environ.get('RUDY', 'rudy'); FIGDIR = _os.environ.get('FIGDIR', '.')  # paths
import pandas as pd, numpy as np
S = SB_REPO + '/results/benchmark_results/sync_fix/'
K = 52
out = []
for dev, tf, pf in (('GPU', 'conv_locked.csv', 'periter_locked.csv'), ('CPU', 'maxcut_cpu_conv.csv', 'cpu_periter_after.csv')):
    p = pd.read_csv(S + pf).set_index(['dtype', 'N']).ms_per_iter
    t = pd.read_csv(S + tf); t['ms'] = t.time_s * 1000
    m = t.groupby(['dtype', 'N']).agg(ms=('ms', 'median'), steps=('steps', 'first'))
    m['t_iter'] = p.reindex(m.index).values
    m['t_setup'] = (m.ms - m.steps * m.t_iter).clip(lower=0)
    m['tts'] = m.t_setup + K * m.t_iter
    m['dev'] = dev; out.append(m.reset_index())
d = pd.concat(out); d.to_csv('results/tts_model.csv', index=False)
print(d.pivot_table(index='N', columns=['dev', 'dtype'], values='tts').round(1).to_string())
print(d.pivot_table(index='N', columns=['dev', 'dtype'], values='t_setup').round(2).to_string())
