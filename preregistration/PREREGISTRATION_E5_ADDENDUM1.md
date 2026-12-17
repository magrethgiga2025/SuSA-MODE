# Addendum 1 to PREREGISTRATION_E5.md (1 December 2026)

Written after the E5 results for the first 12 algorithms were committed and before any AR-MOEA run.

## Added algorithm
AR-MOEA (Tian, Cheng, Zhang, Cheng and Jin, IEEE TEVC 22(4):609-622, 2018), ported line by line from
the PlatEMO source (`AR-MOEA/ARMOEA.m`, `UpdateRefPoint.m`, `CalDistance.m`, `EnvironmentalSelection.m`,
`MatingSelection.m`) to `algorithms/armoea.py`. PlatEMO's OperatorGA (SBX and polynomial mutation,
both with distribution index 20) is reproduced. As for every algorithm in E5, it starts from the
shared initial population, uses the same N = 100 exact reference directions as its initial reference
points, clips out-of-bound values and stops at 30,000 evaluations.

## Groups
main (16 problems), many (16 rows) and runtime, 30 seeds (runtime 5), exactly as in the E5
pre-registration. The dtlz6 and sens groups concern SuSA-MODE only and are not rerun.

## Analysis
Unchanged. `analyze_e5.py` is rerun on all 13 algorithms; the Holm families, the Friedman ranks, the
critical differences and the E5-1 and E5-4 verdicts therefore change with k = 13. Both the 12-algorithm
results (commit of the E5 results) and the 13-algorithm results are kept and reported; the
13-algorithm analysis is the one in the paper.

## Recent methods
Up to three recent methods may be added by a further addendum, under the same rules, before their runs.
