"""Summarise results/ from run_jetson.sh into the numbers that decide go / no-go.
Usage: python3 summarize.py results_dir"""
import sys, os, csv, glob, numpy as np
R = sys.argv[1]; SLOT_MS = 0.5; FULL_MHZ = 100.0   # one batch = one 100 MHz / 30 kHz slot (273 PRBs)
for lat in sorted(glob.glob(os.path.join(R, "*_latency.csv"))):
    name = os.path.basename(lat).split("_")[0]
    rows = list(csv.DictReader(open(lat))); K = np.array([float(r["K"]) for r in rows])
    ev = np.array([float(r["event_mean_us"]) for r in rows]); wl = np.array([float(r["wall_median_us"]) for r in rows])
    s_ev, c_ev = np.polyfit(K, ev, 1); s_wl, c_wl = np.polyfit(K, wl, 1)
    k50 = {int(r["K"]): r for r in rows}.get(50) or rows[-1]
    print(f"[{name}] single problem: {s_ev:.3f} us/iter (GPU events), fixed {c_ev:.1f} us; "
          f"host-observed {s_wl:.3f} us/iter + {c_wl:.1f} us; K=50 wall median {k50['wall_median_us']} us, p99 {k50['wall_p99_us']} us"
          f"  -> per-iteration target 10 us {'MET' if s_wl < 10 else 'MISSED'}")
    thr = os.path.join(R, f"{name}_throughput.csv")
    if os.path.exists(thr):
        rows = list(csv.DictReader(open(thr)))
        for K in sorted({int(r["K"]) for r in rows}):
            rk = [r for r in rows if int(r["K"]) == K]; b = min(rk, key=lambda r: float(r["batch_ms"]))
            ms = float(b["batch_ms"]); mhz = FULL_MHZ * SLOT_MS / ms
            print(f"[{name}]   K={K:<3} full 100 MHz slot ({b['B']} problems): best {b['cfg']} {ms:.3f} ms "
                  f"({float(b['gflops']):.0f} GFLOP/s) -> real-time bandwidth ~{min(mhz, FULL_MHZ):.1f} MHz"
                  f"{' (meets 0.5 ms for full 100 MHz)' if ms <= SLOT_MS else ''}")
    v = os.path.join(R, f"{name}_verify.txt")
    if os.path.exists(v):
        for line in open(v):
            if "BER" in line or "Y4_PT4" in line: print("   ", line.strip())
tg = os.path.join(R, "torch_graph.csv")
if os.path.exists(tg):
    for r in csv.DictReader(open(tg)): print(f"[torch] N={r['N']} B={r['B']} {r['mode']}: {r['us_per_iter']} us/iter")
