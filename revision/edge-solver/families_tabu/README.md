# Tabu at the edge budget on the Appendix C families (cloud, 2026-12-20)
Same instances as revision_source generality/generality.py (rudy from github.com/g-rinaldi/rudy; W/2 of every instance matches generality.csv).
Tabu = baselines/heuristics.tabu, vectorized per move with the same RNG calls (selftest: 12/12 identical to heuristics.tabu).
32 runs per instance, tenures max(10,N/100) (default), N/20, N/5; eta at 0.5N, 1N, 3.2N moves against
max(generality.csv reference, every cut found here). New cuts raised only the torus references (668 -> 686, 1332 -> 1374).
Quality is hardware-independent, so no Jetson run is needed. fam_final.py writes fam_tabu.csv.
