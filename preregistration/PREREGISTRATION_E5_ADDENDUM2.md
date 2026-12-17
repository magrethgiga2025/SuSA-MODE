# Addendum 2 to PREREGISTRATION_E5.md (1 December 2026)

Written after the E5 results with AR-MOEA were committed and before any run of the methods below.

## Added algorithms (recent methods, revision point 11)
| Name | Paper | PlatEMO files ported |
|---|---|---|
| PREA | Yuan, Liu, Gu, Zhang and He, IEEE TEVC 25(1):75-86, 2021 | PREA.m, MatingStrategy.m, PREA_Update.m |
| LMPFE | Tian, Si, Zhang, Tan and Jin, IEEE TSMC: Systems 53(1):623-634, 2023 | LMPFE.m, adaptiveDivision.m, Allocation.m, subGFM.m, subFitness.m, EnvironmentalSelection.m, UpdateTheta.m |
| RVEA-iGNG | Liu, Jin, Heiderich, Rodemann and Yu, IEEE TCYB 52(5):2698-2711, 2022 | RVEAiGNG.m, InitilizeGrowingGasNet.m, TrainGrowingGasNet.m, EnvironmentalSelection.m, UpdateArchive.m |

Ported line by line to `algorithms/recent.py` with PlatEMO's default parameters (LMPFE fPFE = 0.1,
K = 5; RVEA-iGNG alpha = 2 and the network parameters of RVEAiGNG.m; PREA Ps = 0.7) and PlatEMO's
OperatorGA / OperatorGAhalf. As for every E5 algorithm: shared initial population, the N = 100 exact
reference directions where reference vectors are needed, clipping at the bounds, 30,000 evaluations.
Places where MATLAB would divide by zero or meet an empty set are guarded and marked in the code;
PlatEMO behaviour that looks unintended (for example the radius test in LMPFE's Allocation.m, which
never fires) is kept as written and marked. These are not the authors' own code.

## Groups and analysis
main, many and runtime, exactly as in addendum 1. `analyze_e5.py` is rerun on all 16 algorithms; the
13-algorithm results are kept (results/e5_verdicts_13alg.txt) and the 16-algorithm analysis is the one
in the paper. No further algorithms will be added.
