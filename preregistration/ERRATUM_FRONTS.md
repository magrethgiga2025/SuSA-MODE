# Note on reference fronts (2026-11-28, before the corrected E2/E2b/P4 runs)

Found by check_repeatability.py, check_fronts.py and validate_wfg_fronts.py:

1. The algorithms are deterministic across processes (identical initial and final
   populations), but pymoo 0.6.1.6 returns a different randomly sampled 136-point true
   front for WFG1-WFG8 on each call. Every run was scored against its own random front and
   its own HV reference point (1.1 x front maximum), which adds run-to-run measurement noise
   to HV, IGD and IGD+ on these problems. WFG9 and all non-WFG problems are deterministic.
2. pymoo's WFG2 front also contains dominated points: 33% of its points are dominated by
   pymoo's own evaluations of Pareto-optimal solutions (WFG3: 1%, WFG1 and WFG4-9: 0%).
   IGD and IGD+ on WFG2 were therefore measured partly against unreachable reference points.

Correction (utils/fixed_fronts.py): one deterministic, evenly spread front per problem,
stored in results/fronts/ and reused by every run:
  * WFG4-WFG9: exact scaled-sphere points on 5050 Das-Dennis directions (pymoo's points lie
    on this sphere to 1e-14);
  * WFG1-WFG3: pymoo's own evaluations of 20000 Pareto-optimal decision vectors (seed
    12345), non-dominated filter, thinned to the nearest point per Das-Dennis direction.
An attempt to build WFG1 from the published shape functions gave a front that dominates
every evaluation of pymoo's WFG1, i.e. pymoo's WFG1 differs from the textbook formulas; the
front is therefore taken from the problem exactly as implemented.

All E2, E2b and point 4 configurations are rerun with these fronts; final populations are
saved (results/heldout_F/) so that later re-scoring needs no rerun. Configurations, seeds,
initial populations, budgets, decision rules and analysis scripts are unchanged. The first
results are kept as results/heldout_raw_v1_random_fronts.csv and both will be reported.
The main 16-problem benchmark (WFG1, WFG4, WFG6) is affected in the same way and is rerun
with the same fronts. Also found: the first point 4 run used the old koa2.py (the file was
read-only and the copy failed), so KOA-II-PopGuide-SF was not scale-free in that run.
