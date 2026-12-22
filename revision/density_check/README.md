# Edge density check (2026-12-21, cloud CPU, quality only)

No time or energy was measured here. eta is the paper's normalized quality, scored against the best cut found by any run in this check (not the paper's best-known cuts). Graphs are new random ones, not the Rudy benchmark graphs. 5 graphs per family at 1000 and 2000 nodes, 2 at 4500.
Solver code was checked: tabu, SA and SB reached the brute-force optimum on 20, 20 and 19 of 20 small problems; SB mean quality matches `sb_fast.py` within 0.4% (300 nodes, 0/1).

## 1. Density and each solver (0/1 graphs, 5% to 90%)

| Solver, budget | 1000 nodes | 2000 | 4500 |
|---|---|---|---|
| Tabu, 0.5N moves | 0.904-0.910 | 0.906-0.910 | 0.905-0.910 |
| SA, 8 sweeps, T0 scaled to weight spread | 0.900-0.916 | 0.906-0.916 | 0.906-0.915 |
| SB, paper setting, K = 52, density 5-50% | 0.899-0.904 | 0.896-0.901 | 0.898-0.900 |
| same, 75% | 0.870 | 0.862 | diverges |
| same, 90% | 0.335 | 0.330 | diverges |

- The paper's SB point (alpha 0.3, beta 1.0, dt 0.4) fails above mean degree about 2,440, as the paper's own beta_max formula predicts. At 4500 nodes: eta 0.904 at 52% density, diverged at 54%. At 3000 nodes: 0.817 at 80%, diverged at 85%. The 50% benchmark at 4500 nodes sits just inside the edge (beta_max = 1.04). See `edge.csv`.
- Ballistic SB (32 agents, eta >= 0.99) needs more iterations as density rises: at 2000 nodes about 200 at 5-10%, 400 at 50%, 800 at 75%, 1600 at 90% (budgets tested double each time).
- On dense +-1 or Gaussian weights ballistic SB needs 100-200 iterations with a matched dt. Tabu barely changes. This fits SB's K2000 lead.
- SA's T0 = 0.25 sqrt(N) assumes 50% 0/1 graphs. For other weights use T0 = 0.5 x (std of weights) x sqrt(N). Unscaled SA is far worse on +-1 weights. Run 8 (K2000) already used 0.5 sqrt(N).
- Tabu tenure N/20 is fine at every density; the default max(10, N/100) is worse in long runs, more so on sparse graphs.

## 2. MIMO

Actual couplings (`mimo_structure.csv`), i.i.d. Rayleigh: 96.8% dense for 16x16 QPSK and 16-QAM, 98.4% for 32x32 QPSK. The only zeros are structural (real and imaginary part of the same stream, and the equivalent in 16-QAM). Weights are signed with mean near 0, and there is a field on every spin about 1.4 times the coupling noise (QPSK, 10 dB).

Chance that one run finds the best known solution (400 problems, 4 random starts each):

| 64 spins | 50% 0/1 | 97% 0/1 | 100% +-1 | MIMO QPSK 10 dB | MIMO 16-QAM 22 dB |
|---|---|---|---|---|---|
| Tabu, N moves | 0.29 | 0.09 | 0.29 | 0.89 | 0.01 |
| Tabu, 2N moves | 0.57 | 0.14 | 0.55 | 0.98 | 0.03 |
| SA, 16 sweeps | 0.24 | 0.02 | 0.24 | 0.82 | 0.01 |
| SB, K = 50 | 0.24 | 0.00 | 0.46 | 0.92 | 0.03 |

(Tabu starts from random spins here; the paper's MIMO tabu starts from MMSE.)

- 50% 0/1 graphs behave like fully dense +-1 graphs for tabu and SA. Raising 0/1 density toward 97% makes a worse stand-in, not a better one.
- No random graph predicts MIMO: QPSK is much easier (the field helps), 16-QAM much harder.
- 64 streams at 4096-QAM (768 spins, 44 dB): every solver and budget tested ends with an error energy above the best solution more than 100 times MMSE's (median of 10 problems). A 768-spin QPSK problem is solved almost at once. So spin count does not carry the MAXCUT results over to the 6G case.
- The paper's MIMO section uses real channel problems, so its numbers do not depend on the 50% choice.

## 3. Side finding: SB with the mean weight removed

Replacing the 0/1 matrix by (A - mean) inside SB, and scoring on the original graph, removes the density limit and lets dt rise to 1.0. Iterations for eta >= 0.99 with 32 agents at 50% density:

| Nodes | plain, P at K = 200 / 400 | mean removed, P at K = 100 / 200 |
|---|---|---|
| 1000 | 0.92 / 1.00 | 0.92 / 1.00 |
| 2000 | 0.00 / 1.00 | 0.42 / 1.00 |
| 4500 | 0.00 at 200, 400 not run | 2 of 4 / 4 of 4 |

3 graphs each at 1000 and 2000 (12 trials), 2 graphs at 4500 (4 trials). The product becomes Ax - mean*sum(x), one extra sum per iteration; its cost on the Jetson is not measured. It does not help the short K = 52 setting. If the time per iteration holds, SB's Table "time to high quality" entries would fall by about 2x or more, which could change who leads at 4500 nodes (SA 315 ms, SB 586 ms now).

## Proposed wording (not applied)

- Sec. III-B, replace "the dense, all-to-all-coupled regime of MIMO detection and of the dedicated SB accelerators cited above" with: "a density that maximizes the weight variance p(1-p) of an unweighted graph and matches the 60-node task of the CIM chip. MIMO problems differ: they are 97 to 98% dense with signed weights and a field, so Section [MIMO] measures them directly."
- Same section, about 800 spins for 6G: add "in spin count only; high-order QAM adds a wide range of weights that these graphs do not represent."
- Operating window: add that the fixed setting holds up to mean degree about 2,440, i.e. 54% density at 4500 nodes.

Files: `main.csv`, `big.csv` (density sweep), `mimo.csv`, `edge.csv`, `sb_dense_fix.csv`, `scripts/`. The 4500-node mean-removed run is printed by `scripts/big_center.py`.
