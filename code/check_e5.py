"""Quick check of every E5 configuration before the full runs (5 generations, seed 1).
Writes to results_check/, not results/. Expect ALL OK and n_eval = 500 on every line
(DTLZ2 M=10 and other rows whose reference directions give N = 100 as well)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import multiprocessing as mp
import config_e5 as C
import run_e5

C.N_GEN, C.MAX_EVALS, C.TRACE_EVERY_GEN = 5, 500, 1
run_e5.RES = Path(__file__).resolve().parent / "results_check"


def one(t):
    return run_e5.run(t)


if __name__ == "__main__":
    tasks = [("main", p, M, a, 1) for p, M in (("ZDT1", 2), ("DTLZ2", 3), ("WFG4", 3), ("LSMOP9", 3))
             for a in C.ALGS_MAIN]
    tasks += [("many", "DTLZ2", M, a, 1) for M in (5, 10) for a in C.ALGS_MAIN]
    import sys
    if "--new" in sys.argv:                       # addendum check: only the added algorithms
        new = [a for a in C.ALGS_MAIN if a not in ("SuSA-MODE", "NSGA-II", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA2",
                                                   "CMOPSO", "SMS-EMOA", "GDE3", "NSGA3-DE-SF", "MOEA/D-DE", "MOEA/D-FRRMAB",
                                                   "AR-MOEA")]
        tasks = [t for t in tasks if t[3] in new] + [("many", p, 8, a, 1) for p in ("DTLZ7", "WFG4", "MaF4") for a in new]
    tasks += [("many", p, 8, "SuSA-MODE", 1) for p in ("DTLZ7", "WFG4", "MaF4")]
    tasks += [("dtlz6", "DTLZ6", 3, a, 1) for a in C.DTLZ6_ALGS]
    tasks += [("sens", "WFG6", 3, a, 1) for a in ("SuSA-MODE-H2-A0.5", "SuSA-MODE-H20-A2.0")]
    for g, n, M in {(t[0], t[1], t[2]) for t in tasks}:
        run_e5.front(g, n, M)
    with mp.Pool(min(len(tasks), 40)) as p:
        rows = p.map(one, tasks)
    bad = 0
    for r in rows:
        ok = r["status"] == "ok" and r["n_eval"] == 500
        bad += not ok
        print(f"{r['group']:5s} {r['problem']:7s} M={r['M']:<2d} {r['algorithm']:20s} {r['status']:5s} "
              f"n_eval={r['n_eval']:<5d} HV={r['HV']:.4g} IGD+={r['IGDplus']:.4g} t={r['wall_seconds']}s "
              f"{'' if ok else '<-- ' + r['error']}")
    print("ALL OK" if bad == 0 else f"{bad} PROBLEM(S)")
