"""
E5 (revision point 16): final benchmark configuration. Every run uses the frozen SuSA-MODE
(tag susa-mode-frozen-v1), the shared initial population per (problem, seed), the fixed reference
fronts (ERRATUM_FRONTS.md) and the budget of the original study (N = 100, 300 generations,
30,000 evaluations including the initial population).

Groups
  main      16 benchmark problems (config.PROBLEMS), 30 seeds
  many      DTLZ2, DTLZ7, WFG4, MaF4 with M = 3, 5, 8, 10, 30 seeds
  dtlz6     DTLZ6 with midpoint bound repair instead of clipping (SuSA-MODE-MID), 30 seeds
  sens      H x N_A/N grid on six problems, 30 seeds
  runtime   six problems, 5 seeds, run with few workers so wall times are comparable

Algorithms added later (AR-MOEA, recent methods) are appended to ALGS_MAIN; the runner skips
finished runs, so earlier results are kept.
"""
POP_SIZE, N_GEN, N_RUNS = 100, 300, 30
MAX_EVALS = POP_SIZE * N_GEN                 # 30,000, initial population included (pymoo counting)
TRACE_EVERY_GEN = 10                         # convergence curves: IGD and IGD+ every 10 generations

ALGS_MAIN = ["SuSA-MODE",
             "NSGA-II", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA2", "CMOPSO", "SMS-EMOA", "GDE3",
             "NSGA3-DE-SF",                  # NSGA-III + DE under the same scale-free normaliser
             "MOEA/D-DE", "MOEA/D-FRRMAB",   # closest baselines (point 11)
             "AR-MOEA",                      # addendum 1: port of PlatEMO
             "PREA", "LMPFE", "RVEA-iGNG"]   # addendum 2: recent methods, ports of PlatEMO

SIX = ["DTLZ2", "DTLZ7", "WFG6", "WFG9", "MaF4", "LSMOP9"]   # problems of Fig2 / Fig5

H_GRID = [2, 5, 10, 20]
A_GRID = [0.5, 1.0, 1.5, 2.0]
SENS_ALGS = [f"SuSA-MODE-H{h}-A{a}" for h in H_GRID for a in A_GRID]

DTLZ6_ALGS = ["SuSA-MODE-MID"]               # compared with the main-group runs on DTLZ6

RUNTIME_SEEDS = 5
