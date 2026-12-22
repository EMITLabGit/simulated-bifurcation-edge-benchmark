import os, csv, glob, numpy as np
REPO = os.environ.get("SB_REPO", os.path.expanduser("~/simulated-bifurcation-edge-benchmark"))
CACHE = os.path.expanduser("~/sb_graph_cache"); os.makedirs(CACHE, exist_ok=True)
def graph(n, s):
    c = f"{CACHE}/g{n}_50_{s}.npy"
    if os.path.exists(c): return np.load(c)
    p = f"{REPO}/MAXCUT_datasets/Course_Grain/g{n}_50_{s}.txt"
    if not os.path.exists(p): p = f"{REPO}/MAXCUT_datasets/Course_Grain/g{n}/g{n}_50_{s}.txt"
    with open(p) as f:
        N, m = map(int, f.readline().split()); d = np.loadtxt(f, ndmin=2)
    A = np.zeros((N, N), dtype=np.uint8); i = d[:, 0].astype(int) - 1; j = d[:, 1].astype(int) - 1
    A[i, j] = 1; A[j, i] = 1; np.save(c, A); return A
def refs():
    r = {}
    for f in ("standard_ground_truths.csv", "course_grain_ground_truths.csv"):
        fp = f"{REPO}/{f}"
        if os.path.exists(fp):
            for d in csv.DictReader(open(fp)): r[d["Name"]] = max(r.get(d["Name"], 0.0), float(d["MAXCUT"]))
    return r
def _find_oc():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h + "/name").read().strip() == "soctherm_oc": return h + "/oc3_event_cnt"
        except OSError: pass
_OC = _find_oc()
def oc3(): return int(open(_OC).read()) if _OC else -1
def rand_spins(n, seed): return np.where(np.random.default_rng(seed).random(n) < .5, -1, 1).astype(np.int32)
