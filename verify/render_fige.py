import csv
from collections import defaultdict
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import statistics as st
d = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open('fige_curves_cpu.csv')):
    d[(r['domain'], int(r['N']))][int(r['k'])].append(float(r['frac']))
MARK = {100: "o", 1000: "s", 4500: "^"}
for label in ['maxcut', 'qubo']:
    plt.figure(figsize=(6.0, 4.2))
    for n in [100, 1000, 4500]:
        ks = sorted(d[(label, n)])
        ys = [st.mean(d[(label, n)][k]) for k in ks]
        plt.plot(ks, ys, lw=1.8, marker=MARK[n], markevery=4, ms=5, label="$N=%d$" % n)
    plt.axhline(98.0, color="grey", ls=":", lw=1)
    plt.xlabel("Number of iterations")
    plt.ylabel("Trials within 2% of best cut (%)")
    plt.ylim(-2, 103); plt.xlim(0, 100); plt.grid(alpha=0.25); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("figE_conv_iters_%s.png" % label, dpi=150); plt.close()
    print("saved", label)
