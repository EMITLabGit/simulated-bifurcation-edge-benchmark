"""
bench_to_convergence.py  --  Direct end-to-end "run to convergence" benchmark.

RUN THIS ON THE JETSON (needs torch + CUDA + the FIXED simulated_bifurcation library).

It times running each graph for its converged iteration count at the CORRECTED
operating point, and writes:
    benchmark_results/to_convergence/course_results_<dev>_<dtype>_<dom>.csv
with the same 4-column format the paper's plot scripts expect:
    filename , cut_value , internal_compute_time_seconds , ram_mb

Why this exists: the previous course_results_* data was measured 2026-05-05,
BEFORE the alpha/adjacency-coupling fix (2026-06-30), so it used the wrong
operating point (self=0.35, adj=0.289, old per-size time steps) and stale
convergence counts. This driver uses the corrected values below.

Usage (defaults = everything):
    python bench_to_convergence.py
Chunked / filtered:
    python bench_to_convergence.py --dev cuda --dtype fp16,fp32 --dom maxcut
    python bench_to_convergence.py --sizes g100,g500,g1000
Resume-safe: rows already present in a CSV are skipped, so you can stop/restart.
Fresh start for a config: delete its CSV (or pass --overwrite).
"""

import os, sys, csv, argparse
import torch
import maxcut
import src.simulated_bifurcation as sb
from tests.benchmarker import measure_performance

# ── CORRECTED operating point (post alpha-fix) ────────────────────────────────
ALPHA = 0.3     # self_coupling_coefficient
BETA  = 1.0     # adjacency_coupling_coefficient
DT    = 0.4     # time_step
NOISE = False   # zeta disabled (no measurable effect)

# ── CORRECTED iteration counts (individual-agent convergence study) ───────────
# Exactly the counts reported in the paper (no +2 margin) so measured totals
# match the reconstruction total = per_iter_time x ITERS[size].
ITERS = {
    'g100': 82, 'g500': 22, 'g1000': 16, 'g1500': 12, 'g2000': 10,
    'g2500': 8, 'g3000': 7, 'g3500': 6, 'g4000': 5, 'g4500': 5,
}

DTYPE_MAP = {
    'fp16': torch.float16, 'fp32': torch.float32,
    'fp64': torch.float64, 'int8': torch.int8,
}

COURSE_DIR = 'MAXCUT_datasets/Course_Grain'
OUT_DIR    = 'benchmark_results/to_convergence'


def evaluate_all_agents_vectorized(spin_vectors, num_nodes, adjacency_array):
    device = spin_vectors.device
    if not isinstance(adjacency_array, torch.Tensor):
        adjacency_array = torch.from_numpy(adjacency_array).float().to(device)
    if spin_vectors.dim() == 1:
        spin_vectors = spin_vectors.unsqueeze(0)
    spin_i = spin_vectors.unsqueeze(2)
    spin_j = spin_vectors.unsqueeze(1)
    cut_indicator = (1 - spin_i * spin_j) / 2
    cut_values = (cut_indicator * adjacency_array.unsqueeze(0)).sum(dim=(1, 2)) / 2
    return cut_values


def run_one(full_path, dom, device, dtype, steps):
    """Run a single graph for `steps` iterations; return (cut_value, internal_time, ram)."""
    num_nodes, num_edges, array = maxcut.import_maxcut(full_path)
    domain = 'spin'
    if dom == 'qubo':
        array = maxcut.adjacency_to_maxcut_qubo(array)
        domain = 'binary'

    sb.set_env(
        time_step=DT,
        self_coupling_coefficient=ALPHA,
        adjacency_coupling_coefficient=BETA,
        noise=NOISE,
    )

    result, _wall, ram = measure_performance(
        sb.minimize, array,
        domain=domain, device=device, max_steps=steps,
        dtype=dtype, agents=1, verbose=False, early_stopping=False,
    )
    spin_vector, spin_value, internal_time = result
    if dom == 'qubo':
        cut_value = float(spin_value * -1)
    else:
        cut_value = float(evaluate_all_agents_vectorized(spin_vector, num_nodes, array))
    return cut_value, internal_time, ram


def done_files(csv_path):
    if not os.path.exists(csv_path):
        return set()
    done = set()
    with open(csv_path) as f:
        for line in f:
            p = line.split(',')
            if p and p[0].strip():
                done.add(p[0].strip())
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev',   default='cpu,cuda')
    ap.add_argument('--dtype', default='fp16,fp32,fp64,int8')
    ap.add_argument('--dom',   default='maxcut,qubo')
    ap.add_argument('--sizes', default=','.join(ITERS.keys()))
    ap.add_argument('--overwrite', action='store_true', help='delete each CSV before writing')
    args = ap.parse_args()

    devs   = [x for x in args.dev.split(',')   if x]
    dtypes = [x for x in args.dtype.split(',') if x]
    doms   = [x for x in args.dom.split(',')   if x]
    sizes  = [x for x in args.sizes.split(',')  if x]
    os.makedirs(OUT_DIR, exist_ok=True)

    for dev in devs:
        if dev == 'cuda' and not torch.cuda.is_available():
            print('[skip] cuda not available'); continue
        for dt in dtypes:
            if dt not in DTYPE_MAP:
                print(f'[skip] unknown dtype {dt}'); continue
            torch_dtype = DTYPE_MAP[dt]
            for dom in doms:
                csv_path = os.path.join(OUT_DIR, f'course_results_{dev}_{dt}_{dom}.csv')
                if args.overwrite and os.path.exists(csv_path):
                    os.remove(csv_path)
                already = done_files(csv_path)

                # one warm-up (esp. GPU cold start) — result discarded
                try:
                    warm = os.path.join(COURSE_DIR, sizes[0],
                                        sorted(os.listdir(os.path.join(COURSE_DIR, sizes[0])))[0])
                    run_one(warm, dom, dev, torch_dtype, 5)
                except Exception as e:
                    print(f'[warm-up warn] {dev}/{dt}/{dom}: {e}')

                print(f'\n=== {dev} | {dt} | {dom}  ->  {csv_path} ===')
                with open(csv_path, 'a', newline='') as fh:
                    writer = csv.writer(fh)
                    for size in sizes:
                        steps = ITERS[size]
                        dpath = os.path.join(COURSE_DIR, size)
                        files = sorted(f for f in os.listdir(dpath)
                                       if os.path.isfile(os.path.join(dpath, f)))
                        for i, fn in enumerate(files, 1):
                            if fn in already:
                                continue
                            try:
                                cut, t, ram = run_one(os.path.join(dpath, fn),
                                                      dom, dev, torch_dtype, steps)
                                writer.writerow([fn, cut, t, ram if ram is not None else 0])
                                fh.flush()
                                print(f'  {size} {i:2d}/{len(files)} {fn}: {steps} steps  {t*1000:.2f} ms')
                            except Exception as e:
                                print(f'  [FAIL] {dev}/{dt}/{dom}/{fn}: {e}')
    print('\nDone. CSVs in', OUT_DIR)


if __name__ == '__main__':
    main()
