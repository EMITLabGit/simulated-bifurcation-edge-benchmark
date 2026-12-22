"""Fig: per-solve time at eta ~0.91 vs N on the Jetson. Latency (one problem) solid, throughput (per solve in a batch) dashed.
Tabu and GPU tabu: run 3 (2026-12-15/16, re-timed on a quiet board 2026-12-20, ratios 0.998-1.005).
SB: run 9 (2026-12-21), mean weight removed, K = 20; batched = best P; graph and eager = PyTorch FP16, one agent.
SA: run 6 (2026-12-20), 8 sequential sweeps, median over graphs; 1 core (sa1 t_med) and 6 cores (sa6, per solve)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
N=[100,500,1000,1500,2000,2500,3000,3500,4000,4500]
sb_eager=[5.735,5.707,5.980,5.776,6.015,8.256,10.584,15.318,16.803,24.316]
sb_graph=[0.426,0.609,1.494,3.055,4.867,7.695,10.083,14.645,16.065,23.566]
fused=[0.156,0.242,0.335,0.653,0.859,1.331,1.583,2.354,2.658,3.823]
tabu1=[0.0553,0.3018,1.0283,2.2128,3.8435,5.9786,8.5810,11.6248,15.0539,19.1202]
sa1=[0.0440,0.2080,0.6267,1.3285,2.2575,3.6739,5.3436,7.3122,9.3697,11.9265]
fbatch=[0.0221,0.0994,0.1901,0.5299,0.7200,1.2847,1.5408,2.3001,2.6047,3.5659]
tabu6=[0.0105,0.0662,0.2260,0.4649,0.8538,1.2309,1.6733,2.4742,3.2072,3.6767]
sa6=[0.0095,0.0496,0.1806,0.3831,0.6235,0.9228,1.2725,1.6704,2.1080,2.5949]
gtabu=[0.00230,0.02171,0.06754,0.15170,0.27499,0.42060,0.67364,0.98040,1.19859,1.47923]
k=dict(ms=2.5,lw=0.9)
fig,ax=plt.subplots(figsize=(3.5,2.9))
ax.plot(N,sb_eager,'-',marker='^',color='0.55',label='GPU SB, eager',**k)
ax.plot(N,sb_graph,':',marker='o',color='C0',label='GPU SB, CUDA graph',**k)
ax.plot(N,fused,'-',marker='o',color='C1',label='GPU SB, fused 1-bit',**k)
ax.plot(N,tabu1,'-',marker='s',color='C3',label='Tabu, 1 Arm core',**k)
ax.plot(N,sa1,'-',marker='v',color='C4',label='SA, 1 Arm core',**k)
ax.plot(N,fbatch,'--',marker='o',color='C1',mfc='none',label='GPU SB fused, batched (per solve)',**k)
ax.plot(N,tabu6,'--',marker='s',color='C3',mfc='none',label='Tabu, 6 cores (per solve)',**k)
ax.plot(N,sa6,'--',marker='v',color='C4',mfc='none',label='SA, 6 cores (per solve)',**k)
ax.plot(N,gtabu,'--',marker='D',color='C2',mfc='none',label='GPU tabu (per solve)',**k)
ax.set_yscale('log'); ax.set_xlabel('Nodes N'); ax.set_ylabel(r'Time per solve at $\eta\approx0.91$ (ms)')
ax.grid(alpha=0.25,lw=0.4,which='both'); ax.legend(fontsize=5.3,frameon=False,ncol=1,loc='lower right')
fig.tight_layout(); fig.savefig('fig_edge_eta091.pdf'); fig.savefig('check.png',dpi=200); print('ok')
