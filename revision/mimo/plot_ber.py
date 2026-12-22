"""Plot ber_cpu.csv -> ber_cpu.png (4 panels, log BER vs SNR)."""
import sys, csv, collections, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = sys.argv[1] if len(sys.argv) > 1 else "ber_cpu.csv"; out = sys.argv[2] if len(sys.argv) > 2 else "ber_cpu.png"
D = collections.defaultdict(list)
for r in csv.DictReader(open(src)):
    D[(r["mod"], int(r["Nt"]), int(r["Nr"]), r["detector"])].append((float(r["snr_db"]), float(r["ber"]), r["ml_capped_frac"]))
COL = {"ZF": "#9c9c9c", "MMSE": "#f47230", "SB": "#257de0", "ML": "#000000", "RSB": "#00b894"}
MK = {"ZF": "v", "MMSE": "s", "SB": "o", "ML": "D", "RSB": "^"}
panels = [("qpsk", 16, 16, ["ZF", "MMSE", "SB K=50", "ML (sphere)"]),
          ("qpsk", 32, 32, ["ZF", "MMSE", "SB K=25", "SB K=50"]),
          ("qpsk", 16, 32, ["ZF", "MMSE", "SB K=50", "ML (sphere)"]),
          ("16qam", 16, 16, ["MMSE", "SB K=100", "RSB reg=20 K=100 x8 agents", "ML (sphere)"])]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, (mod, Nt, Nr, dets) in zip(axs, panels):
    for det in dets:
        pts = [p for p in D[(mod, Nt, Nr, det)] if p[1] > 0]
        if not pts: continue
        fam = det.split()[0].replace("(sphere)", ""); 
        ls = ":" if det == "SB K=25" else "-"
        x = [p[0] for p in pts]; y = [p[1] for p in pts]
        ax.semilogy(x, y, ls, color=COL.get(fam, "#257de0"), marker=MK.get(fam, "o"), ms=7, lw=2, label=det)
        if fam == "ML":   # hollow markers where the sphere decoder hit its node cap (>5% of frames)
            bad = [p for p in pts if p[2] and float(p[2]) > 0.05]
            ax.plot([p[0] for p in bad], [p[1] for p in bad], "o", ms=13, mfc="none", mec="#e24d8b", mew=1.5)
    ax.set_title(f"{mod.upper()} {Nt}x{Nr} (Nt x Nr)", fontsize=11)
    ax.set_xlabel("SNR per receive antenna (dB)"); ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    ax.set_ylim(1e-5, 0.6); ax.legend(fontsize=8, frameon=False, loc="lower left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("BER (i.i.d. Rayleigh, 2000 frames/point)")
fig.text(0.5, -0.02, "Circled ML points: sphere decoder hit its node cap on >5% of frames, so that point is not true ML. "
         "No ML curve for 32x32 (intractable). Points at BER=0 omitted.", ha="center", fontsize=9, color="#555")
fig.tight_layout(); fig.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out)
