"""INA3221 power sampler for Jetson Orin (VDD_IN = whole module input, VDD_CPU_GPU_CV, VDD_SOC).
As a module: with Power() as p: ...; p.result -> dict of mean W per rail over the block.
As a CLI:    python3 power.py [--warm S] -- cmd args...   runs cmd, prints mean W per rail (skipping first S s)."""
import glob, os, threading, time, sys, subprocess, json
def _rails():
    rails = []
    for h in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*") + glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if "ina3221" not in open(h + "/name").read(): continue
        except OSError: continue
        for lab in sorted(glob.glob(h + "/in*_label")):
            k = os.path.basename(lab).split("_")[0][2:]
            name = open(lab).read().strip()
            v, c = f"{h}/in{k}_input", f"{h}/curr{k}_input"
            if os.path.exists(v) and os.path.exists(c) and name and not name.lower().startswith("sum"):
                rails.append((name, v, c))
        if rails: break
    return rails
RAILS = _rails()
def read():
    out = {}
    for name, v, c in RAILS:
        try: out[name] = int(open(v).read()) * int(open(c).read()) / 1e6   # mV*mA -> W
        except (OSError, ValueError): pass
    return out
class Power:
    def __init__(self, period=0.01, warm=0.0): self.period, self.warm, self.samples = period, warm, []
    def _run(self):
        t0 = time.time()
        while not self._stop.is_set():
            r = read()
            if r and time.time() - t0 >= self.warm: self.samples.append(r)
            time.sleep(self.period)
    def __enter__(self):
        self._stop = threading.Event(); self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self
    def __exit__(self, *a):
        self._stop.set(); self._t.join()
        keys = self.samples[0].keys() if self.samples else []
        self.result = {k: sum(s[k] for s in self.samples) / len(self.samples) for k in keys}
        self.result["n_samples"] = len(self.samples)
def fmt(r): return ",".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
if __name__ == "__main__":
    a = sys.argv[1:]; warm = 0.0
    if a and a[0] == "--warm": warm = float(a[1]); a = a[2:]
    if a and a[0] == "--": a = a[1:]
    if not a:
        print("rails:", [r[0] for r in RAILS]); print(fmt(read())); sys.exit(0)
    with Power(warm=warm) as p: rc = subprocess.call(a)
    print("POWER", " ".join(a), "|", fmt(p.result), flush=True); sys.exit(rc)
