# SB code verification (cloud, 2026-12-16)

Plain-language summary of what was checked, without reading the solver code.

## How
- **Independent cut checker** (`refcut.py`, 12 lines): reads the graph file and counts edges whose two ends have different spins. Every cut below was recounted with it from the solver's own output spins.
- **Graphs**: regenerated from scratch with `rudy` (same generator and seeds as the paper) and the N=60 set from its numpy seeds; the N=60 edge counts match the stored list exactly.
- **Exact answers**: brute force over every possible cut (10-30 nodes).
- **Reference SB** (`refsb.py`): written from the equations only, float64.

## Results
| # | Check | Result |
|---|---|---|
| 1 | Solver's own cut number == my independent recount | PASS, every run (tabu C, PyTorch SB cc/bSB/dSB in FP64/FP32/FP16) |
| 2 | Paper's "ground truth" for 1-10 nodes vs exact (all 2^n cuts) | PASS, 10/10 identical |
| 3 | 20-30 nodes, 12 graphs: exact optimum vs tabu and bSB | PASS, both hit the exact optimum on 12/12 |
| 4 | N=60 set (CIM comparison, 100 graphs): stored "ground states" | Never beaten: 2000 tabu restarts match 100/100, bSB matches 94/100 and never exceeds. Not provable exactly here; worst case (SDP upper bound) refs are at most 3.0% low, so the 0.93 threshold is at most 0.958 of a true optimum |
| 5 | 100 nodes x 10 seeds: CSV ground truth vs best found here | Equal on 10/10 (none beaten) |
| 6 | 1000/2000 nodes: CSV ground truth vs best found here | CSV is slightly LOW on 4/5 graphs (by 4-70 edges). eta rescale 0.997-0.999 (1000), 0.996-0.997 (2000): matches the paper's 0.999 / 0.995 correction |
| 7 | eta at K=52 (paper claims ~0.90) | 0.896-0.900 (1000), 0.901-0.904 (2000), 0.90-0.93 (100), vs CSV refs |
| 8 | Large-graph sanity vs theory (Parisi constant 0.763 for random dense MaxCut) | best-known cuts give 0.765-0.775 at 1000-2000: consistent with near-optimal |
| 9 | PyTorch SB (sb_fast.py) vs my reference SB, same start | Identical spins: 100% in FP64 and FP32 (cc, bSB, dSB, 100-2000 nodes); FP16 98.9-99.5% with same mean cut (FP16 rounding) |
| 10 | Optimized C tabu vs plain reference tabu, same start | Identical best cut at every checkpoint, 12/12 runs (100-2000 nodes) |
| 11 | Lean proofs (`lean/SBProofs.lean`, Lean 4.37 core, no sorry) | Proved for ALL graphs/spins: cut formula (W - s'As)/4; flip gain s_k h_k used by tabu/SA; round-to-nearest shift error within +-1/2 step; old floor shift always biased one way |

| 12 | Jetson (2026-12-16, ~/edge_kit/run5c, CUDA 12.6): fused SB kernel (1-bit and int8) vs reference SB | PASS 12/12, 100% identical spins at 100/1000/2000 nodes, cc K=52 and bSB K=208 |
| 13 | Jetson: GPU tabu kernel vs plain reference tabu | PASS 12/12 chains, identical best cut, recount of returned spins agrees |

Jetson log: ~/verify/jetson_check_share.log on the Jetson.

## Not covered
- Timings/energy (no reference exists for those; they are measurements).
- 4500 nodes (rudy takes >20 min per graph here).
- The run 5a "best-known" reference values (only on the Jetson).
