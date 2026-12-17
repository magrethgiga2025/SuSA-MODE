"""
Experiment E2 (revision point 3): component study on held-out problems.
8 configurations x 10 problems x 30 paired seeds, written to
results/heldout_raw.csv. Restartable: finished runs are skipped.

Usage (from code/, with the environment from requirements.txt active):
    python -u run_heldout.py --n-jobs 16
"""
import argparse, os, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd

from config_heldout import (HELDOUT_PROBLEMS, E2_ALGORITHMS, POP_SIZE, N_ARCHIVE,
                            N_GEN, N_RUNS, FE_BUDGET, build_problem)
from algorithms.factory import build_algorithm
from utils.metrics import compute_all_metrics, compute_reference_point
from utils.fixed_fronts import get_front, prewarm_fronts
from utils.common_init import shared_initial_population

OUT = Path(__file__).resolve().parent / "results" / "heldout_raw.csv"
OUT.parent.mkdir(exist_ok=True)
COLS = ["problem", "algorithm", "seed", "HV", "IGD", "IGDplus", "n_solutions", "n_eval",
        "fe_budget", "wall_seconds", "status", "error"]


def igd_plus(F, R):
    """IGD+ (Ishibuchi et al. 2015): mean over reference points z of
    min over solutions a of || max(a - z, 0) ||."""
    F, R = np.asarray(F, float), np.asarray(R, float)
    d = np.maximum(F[None, :, :] - R[:, None, :], 0.0)
    return float(np.sqrt((d ** 2).sum(-1)).min(1).mean())


def one_run(task):
    name, M, kind, kw, alg, seed = task
    from pymoo.optimize import minimize
    t0 = time.time()
    row = dict(problem=name, algorithm=alg, seed=seed, HV=np.nan, IGD=np.nan, IGDplus=np.nan,
               n_solutions=0, n_eval=0, fe_budget=FE_BUDGET, status="error", error="")
    try:
        p = build_problem(kind, kw)
        pf = get_front(name, p)                       # fixed front (utils/fixed_fronts.py)
        ref = compute_reference_point(pf)
        init_X = shared_initial_population(p, POP_SIZE, seed)
        algo = build_algorithm(alg, n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE,
                               seed=seed, init_X=init_X)
        res = minimize(p, algo, ("n_gen", N_GEN), seed=seed, verbose=False)
        F = res.F
        (OUT.parent / "heldout_F").mkdir(exist_ok=True)   # keep final fronts for re-scoring
        np.save(OUT.parent / "heldout_F" / f"{name}__{alg}__{seed}.npy", F)
        m = compute_all_metrics(F, pf, ref)
        row.update(HV=m["HV"], IGD=m["IGD"], IGDplus=igd_plus(F, pf), n_solutions=len(F),
                   n_eval=int(res.algorithm.evaluator.n_eval), status="ok")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        (OUT.parent / "logs").mkdir(exist_ok=True)
        (OUT.parent / "logs" / f"heldout_{name}_{alg}_{seed}.log").write_text(traceback.format_exc())
    row["wall_seconds"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--algorithms", nargs="+", default=E2_ALGORITHMS)
    ap.add_argument("--problems", nargs="+", default=[p[0] for p in HELDOUT_PROBLEMS])
    a = ap.parse_args()
    done = set()
    if OUT.exists():
        d = pd.read_csv(OUT)
        done = set(zip(d.problem, d.algorithm, d.seed))
    tasks = [(n, M, k, kw, alg, s) for (n, M, k, kw) in HELDOUT_PROBLEMS if n in a.problems
             for alg in a.algorithms for s in range(1, N_RUNS + 1) if (n, alg, s) not in done]
    prewarm_fronts([p for p in HELDOUT_PROBLEMS if p[0] in a.problems], build_problem)
    print(f"{len(tasks)} runs to do ({len(done)} already done), {a.n_jobs} workers", flush=True)
    t0, n = time.time(), 0
    with mp.Pool(a.n_jobs) as pool:
        for row in pool.imap_unordered(one_run, tasks):
            n += 1
            pd.DataFrame([row])[COLS].to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            if n % 20 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}] {(time.time()-t0)/60:.1f} min  last={row['problem']}/"
                      f"{row['algorithm']}/s{row['seed']} {row['status']}", flush=True)
    print("Done:", OUT)


if __name__ == "__main__":
    main()
