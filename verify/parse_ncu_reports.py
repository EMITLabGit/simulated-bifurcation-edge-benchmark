import argparse, csv, glob, os, re, sys
HEADER_RE = re.compile(r"^\s*(?P<name>\S.*?)\s*\((?P<grid>\d+,\s*\d+,\s*\d+)\)x\((?P<block>\d+,\s*\d+,\s*\d+)\),\s*Context")
METRIC_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9/()._ \-]+?)\s{2,}(?P<unit>\S+)\s+(?P<val>[\d.,]+)\s*$")
WANT = {"Memory Throughput":"mem_pct","L2 Cache Throughput":"l2_pct","L1/TEX Cache Throughput":"l1_pct","Compute (SM) Throughput":"sm_pct","Achieved Occupancy":"occ_pct"}
def mtag(raw):
    m=re.search(r"(ampere_[a-z0-9_]*?gemm_fp16_\w+?_)",raw)
    if m: return m.group(1).rstrip("_")
    if "gemv2T" in raw: return "gemv2T_kernel_val"
    if "GemvTensorStridedBatched" in raw or "cublasGemv" in raw: return "cublas_gemv_strided_batched"
    return raw.split("(")[0].strip()[:30]
def norm(raw):
    raw=raw.strip()
    if raw.startswith("void "): raw=raw[5:]
    if "Gemv" in raw or "gemv" in raw: return "GEMV("+mtag(raw)+")"
    if "gemm" in raw: return "GEMM("+mtag(raw)+")"
    for k,v in [("CUDAFunctor_add","ew_add"),("MulFunctor","ew_mul"),("compare_scalar","ew_cmp"),("AbsFunctor","ew_abs"),("masked_fill","masked_fill"),("distribution","rng"),("uniform","rng"),("CUDAFunctorOnSelf_add","ew_addself")]:
        if k in raw: return v
    if "clamp" in raw.lower(): return "clamp"
    return raw.split("(")[0].strip()[:40]
def to_us(val,unit):
    v=float(val.replace(",",""));u=unit.lower()
    return {"us":v,"ms":v*1e3,"ns":v/1e3,"s":v*1e6}.get(u,v)
def parse_file(path):
    insts=[];cur=None
    for line in open(path,errors="replace"):
        h=HEADER_RE.match(line)
        if h:
            if cur: insts.append(cur)
            cur={"name":norm(h.group("name")),"grid":h.group("grid").replace(" ",""),"block":h.group("block").replace(" ","")};continue
        if cur is None: continue
        m=METRIC_RE.match(line)
        if m:
            key=m.group("name").strip()
            if key=="Duration" and "dur_us" not in cur: cur["dur_us"]=to_us(m.group("val"),m.group("unit"))
            elif key in WANT and WANT[key] not in cur: cur[WANT[key]]=float(m.group("val").replace(",",""))
    if cur: insts.append(cur)
    return insts
def gsize(p):
    m=re.search(r"_(\d+)\.txt$",os.path.basename(p));return int(m.group(1)) if m else -1
def f(x): return "-" if x is None else (f"{x:.2f}" if isinstance(x,float) else str(x))
def rnd(x): return None if x is None else round(x,2)
def avg(items,key):
    vals=[it[key] for it in items if key in it];return sum(vals)/len(vals) if vals else None
pdir=sys.argv[1]; out=sys.argv[2] if len(sys.argv)>2 else "ncu_summary.csv"
files=sorted(glob.glob(os.path.join(pdir,"sb_profile_*.txt")),key=gsize)
rows=[];ninst=0
for path in files:
    N=gsize(path);insts=parse_file(path)
    if not insts: print(f"  [skip] {os.path.basename(path)}: no kernels");continue
    ninst+=len(insts)
    mm=[it for it in insts if it["name"].startswith(("GEMM","GEMV"))]
    g=mm[0] if mm else {}
    mt="GEMV" if g.get("name","").startswith("GEMV") else ("GEMM" if mm else "-")
    rows.append(dict(graph_N=N,matmul_type=mt,matmul_kernel=g.get("name","-"),n_kernel_instances=len(insts),
        mm_grid=g.get("grid","-"),mm_block=g.get("block","-"),mm_mem_pct=rnd(avg(mm,"mem_pct")),mm_l2_pct=rnd(avg(mm,"l2_pct")),
        mm_l1_pct=rnd(avg(mm,"l1_pct")),mm_sm_pct=rnd(avg(mm,"sm_pct")),mm_occ_pct=rnd(avg(mm,"occ_pct")),
        mm_dur_us=round(sum(it.get("dur_us",0) for it in mm),2),total_kernel_dur_us=round(sum(it.get("dur_us",0) for it in insts),2)))
cols=list(rows[0].keys())
with open(out,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=cols);w.writeheader();w.writerows(rows)
print("\n=== Matmul (J @ X) hot-loop kernel, per graph size ===")
hdr="{:>5} {:>5} {:>10} {:>6} {:>6} {:>6} {:>6} {:>6} {:>9} {:>9}".format("N","type","grid","mem%","L2%","L1%","SM%","occ%","mm_us","tot_us")
print(hdr);print("-"*len(hdr))
for r in rows:
    print("{:>5} {:>5} {:>10} {:>6} {:>6} {:>6} {:>6} {:>6} {:>9} {:>9}".format(r["graph_N"],r["matmul_type"],r["mm_grid"],f(r["mm_mem_pct"]),f(r["mm_l2_pct"]),f(r["mm_l1_pct"]),f(r["mm_sm_pct"]),f(r["mm_occ_pct"]),f(r["mm_dur_us"]),f(r["total_kernel_dur_us"])))
print(f"\nWrote {out}  ({len(rows)} sizes, {ninst} kernel instances)")
print("\n=== Batch (agents) inferred from matmul kernel ===")
for r in rows:
    if r["matmul_type"]=="GEMV": inf="agents == 1 (vector RHS)"
    elif r["matmul_type"]=="GEMM": inf="agents in [2..64] (grid.y={})".format(r["mm_grid"].split(",")[1])
    else: inf="unknown"
    print("  N={:>5}: {:>5} -> {}".format(r["graph_N"],r["matmul_type"],inf))
