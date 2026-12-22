# Re-score of all long-run methods against best-known cuts including run 6 SA (2026-12-20)
Script: edge-solver/run6_sa/refold.py (private repo), run on the Jetson; full output ~/edge_kit/run6_sa/refold_out.txt.
Check: with the old (Table XIV) best-known it reproduces Table XIV (GPU tabu N/20 eta>=0.99: 17.1 / 157 / 1641 ms).

## Best-known per graph: Table XIV -> plus SA (gain)
1000: 6003 +6; others unchanged.  2000: 6000 +6, 6001 +2, 6003 +8, 6004 +11.  4500: 6000 +10, 6001 +7, 6002 +34, 6003 +34, 6004 +78.
SA raised the best-known on 10 of 15 graphs, all five at 4500. Old best-known scores 0.9987 to 1 under the new one.

## TTS99 (ms), fastest configuration, new best-known (old in brackets where it changed)
| Target | N | GPU SB | GPU tabu N/20 | SA 1 core (run 6) | Tabu 1 core N/20 | GPU SA |
|---|---|---|---|---|---|---|
| eta>=0.95 | 4500 | 153 | 140 | 19.2 | 61.5 (default tenure 61.1) | 1137 |
| eta>=0.99 | 1000 | 13.4 | 17.1 | 25.4 (24.0) | 121 | 1015 |
| eta>=0.99 | 2000 | 52.0 | 157 | 95.5 (89.1) | 647 (570) | 2909 |
| eta>=0.99 | 4500 | 586 | 1641 | 315 (303) | 8971 (6793) | 9196 |
| eta>=0.995 | 1000 | 16.5 | 60.8 (57.1) | 65.6 (59.9) | 321 (302) | 2036 |
| eta>=0.995 | 2000 | 102 (101) | 508 (444) | 281 (246) | 2657 (2566) | 8151 |
| eta>=0.995 | 4500 | 626 (586) | 45752 (27591) | 1202 (1210) | 186979 (83229) | 36846 |
Run 5a SA (old Table XIV column): 111 / 1656 / 28793 (was 13882) ms at eta>=0.99.
