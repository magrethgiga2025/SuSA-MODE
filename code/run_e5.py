"""
E5 runner (revision point 16), as pre-registered in PREREGISTRATION_E5.md.

  python -u run_e5.py main    --n-jobs 60
  python -u run_e5.py many    --n-jobs 60
  python -u run_e5.py dtlz6   --n-jobs 30
  python -u run_e5.py sens    --n-jobs 60
  python -u run_e5.py runtime --n-jobs 6       # few workers, so wall times are comparable

Options: --algorithms A B ... (subset), --problems P Q ... (subset), --seeds 1 2 ... (subset).
Restartable: finished (problem, M, algorithm, seed) rows in results/e5_<group>.csv are skipped.

Per run it stores HV, IGD, IGD+ (and HVn, the HV of the front normalised by the reference front,
in the many group), the final non-dominated front (results/e5_F/<group>/) and a convergence trace
of IGD and IGD+ every 10 generations (results/e5_trace/<group>/).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"              # one BLAS thread per worker (see the Phase C pilot)
import argparse, sys, time, traceback
import multiprocessing as mp
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import config_e5 as C

RES = HERE / "results"
COLS = ["group", "problem", "M", "algorithm", "seed", "status", "HV", "HVn", "IGD", "IGDplus",
        "n_solutions", "n_eval", "wall_seconds", "error"]


def safe(s):
    return str(s).replace("/", "_").replace(" ", "_")


# ------------------------------------------------------------------ problems and fronts
def problem_specs(group):
    """List of (problem name, M, builder key)."""
    from config import PROBLEMS
    main = [(p[0], p[1]) for p in PROBLEMS]
    if group == "main":
        return main
    if group == "many":
        from utils.many_objective import MANY_OBJECTIVE_PROBLEMS, M_VALUES
        return [(p, M) for M in M_VALUES for p in MANY_OBJECTIVE_PROBLEMS]
    if group == "dtlz6":
        return [x for x in main if x[0] == "DTLZ6"]
    if group in ("sens", "runtime"):
        return [x for x in main if x[0] in C.SIX]
    raise ValueError(group)


def build(group, name, M):
    if group == "many":
        from utils.many_objective import build_many_objective_problem
        p = build_many_objective_problem(name, M)
        return p[0] if isinstance(p, tuple) else p
    from config import PROBLEMS, build_problem
    spec = {p[0]: p for p in PROBLEMS}[name]
    return build_problem(spec[2], spec[3])


def front(group, name, M, problem=None):
    """Fixed reference front: utils/fixed_fronts.py for the 16 problems, a cached file for the many group."""
    problem = problem if problem is not None else build(group, name, M)
    if group != "many" or M == 3:      # M = 3: the same fixed front as the main set (was a sparser cached front)
        from utils.fixed_fronts import get_front
        return np.asarray(get_front(name, problem), float)
    f = RES / "e5_fronts" / f"{name}_M{M}.npy"
    if f.exists():
        return np.load(f)
    from utils.many_objective import many_objective_pareto_front
    pf = np.asarray(many_objective_pareto_front(problem, name, M), float)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, pf)
    return pf


# ------------------------------------------------------------------ metrics
def nondominated(F):
    F = F[np.all(np.isfinite(F), axis=1)]
    if len(F) == 0:
        return F
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]


def igd_pair(F, pf):
    from pymoo.indicators.igd import IGD
    from pymoo.indicators.igd_plus import IGDPlus
    if len(F) == 0:
        return np.inf, np.inf
    return float(IGD(pf)(F)), float(IGDPlus(pf)(F))


def metrics(group, F, pf):
    import moocore
    from utils.metrics import compute_reference_point, hypervolume
    out = {}
    out["IGD"], out["IGDplus"] = igd_pair(F, pf)
    ref = compute_reference_point(pf)
    if group == "many":
        out["HV"] = float(moocore.hypervolume(F, ref=ref)) if len(F) else 0.0
        lo, hi = pf.min(0), pf.max(0)
        Fn = (F - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        out["HVn"] = float(moocore.hypervolume(Fn, ref=np.full(F.shape[1], 1.1))) if len(F) else 0.0
    else:
        out["HV"] = hypervolume(F, ref) if len(F) else 0.0      # pymoo, cross-checked with moocore
        out["HVn"] = np.nan
    return out


# ------------------------------------------------------------------ one run
def run(task):
    group, name, M, alg, seed = task
    t0 = time.time()
    row = dict(group=group, problem=name, M=M, algorithm=alg, seed=seed, status="error",
               HV=np.nan, HVn=np.nan, IGD=np.nan, IGDplus=np.nan, n_solutions=0, n_eval=0,
               wall_seconds=0.0, error="")
    try:
        from pymoo.optimize import minimize
        from pymoo.core.callback import Callback
        from algorithms.factory import build_algorithm
        from utils.common_init import shared_initial_population
        problem = build(group, name, M)
        pf = front(group, name, M, problem)
        X0 = shared_initial_population(problem, C.POP_SIZE, seed)
        tr = {"n_eval": [], "IGD": [], "IGDplus": []}

        def record(n_eval, F):
            a, b = igd_pair(nondominated(np.asarray(F, float)), pf)
            tr["n_eval"].append(int(n_eval)); tr["IGD"].append(a); tr["IGDplus"].append(b)

        algo = build_algorithm(alg, n_obj=M, pop_size=C.POP_SIZE, n_archive=C.POP_SIZE, seed=seed, init_X=X0)
        if isinstance(algo, dict) and algo["standalone"] in ("PREA", "LMPFE", "RVEA-iGNG"):
            from algorithms.recent import RUNNERS
            _, Fpop, n_eval = RUNNERS[algo["standalone"]](problem, algo["ref_dirs"], X0, C.MAX_EVALS, seed,
                                                          trace=record, trace_every=C.TRACE_EVERY_GEN * C.POP_SIZE)
        elif isinstance(algo, dict) and algo["standalone"] == "AR-MOEA":
            from algorithms.armoea import run_armoea
            _, Fpop, n_eval = run_armoea(problem, algo["ref_dirs"], X0, C.MAX_EVALS, seed,
                                         trace=record, trace_every=C.TRACE_EVERY_GEN * C.POP_SIZE)
        elif isinstance(algo, dict):                                    # MOEA/D-DE, MOEA/D-FRRMAB
            from algorithms.moead_de import run_standalone
            _, Fpop, n_eval = run_standalone(algo["standalone"], problem, algo["ref_dirs"], X0, C.MAX_EVALS,
                                             seed, trace=record, trace_every=C.TRACE_EVERY_GEN * C.POP_SIZE)
        else:
            class Trace(Callback):
                def notify(self, algorithm):
                    if algorithm.n_gen % C.TRACE_EVERY_GEN == 0:
                        record(algorithm.evaluator.n_eval, algorithm.pop.get("F"))
            import contextlib
            from utils.deterministic_rng import deterministic_rng
            ctx = deterministic_rng(seed) if alg in ("GDE3", "CMOPSO") else contextlib.nullcontext()
            with ctx:                      # GDE3 and CMOPSO draw unseeded random numbers otherwise
                res = minimize(problem, algo, ("n_gen", C.N_GEN), seed=seed, verbose=False, callback=Trace())
            Fpop, n_eval = res.pop.get("F"), int(res.algorithm.evaluator.n_eval)
        F = nondominated(np.asarray(Fpop, float))
        row.update(metrics(group, F, pf), n_solutions=len(F), n_eval=int(n_eval), status="ok")
        if group != "runtime":
            for sub in ("e5_F", "e5_trace"):
                (RES / sub / group).mkdir(parents=True, exist_ok=True)
            stem = f"{safe(name)}_M{M}__{safe(alg)}__{seed}"
            np.save(RES / "e5_F" / group / f"{stem}.npy", F)
            np.savez_compressed(RES / "e5_trace" / group / f"{stem}.npz", **{k: np.asarray(v) for k, v in tr.items()})
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        (RES / "logs").mkdir(parents=True, exist_ok=True)
        (RES / "logs" / f"e5_{group}_{safe(name)}_M{M}_{safe(alg)}_s{seed}.log").write_text(traceback.format_exc())
    row["wall_seconds"] = round(time.time() - t0, 2)
    return row


# ------------------------------------------------------------------ driver
def tasks_for(group, algs, probs, seeds):
    specs = [s for s in problem_specs(group) if not probs or s[0] in probs]
    if group == "many":                                   # heavy rows first for load balance
        specs = sorted(specs, key=lambda s: -s[1])
    else:
        specs = sorted(specs, key=lambda s: 0 if s[0].startswith(("LSMOP", "MaF")) else 1)
    if algs is None:
        algs = {"main": C.ALGS_MAIN, "many": C.ALGS_MAIN, "dtlz6": C.DTLZ6_ALGS,
                "sens": C.SENS_ALGS, "runtime": C.ALGS_MAIN}[group]
    if seeds is None:
        seeds = range(1, (C.RUNTIME_SEEDS if group == "runtime" else C.N_RUNS) + 1)
    return [(group, n, M, a, s) for (n, M) in specs for s in seeds for a in algs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["main", "many", "dtlz6", "sens", "runtime"])
    ap.add_argument("--n-jobs", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--algorithms", nargs="+")
    ap.add_argument("--problems", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    csv = RES / f"e5_{a.group}.csv"
    tasks = tasks_for(a.group, a.algorithms, a.problems, a.seeds)
    for name, M in {(t[1], t[2]) for t in tasks}:          # fronts once, in the main process
        pf = front(a.group, name, M)
        print(f"  front {name} M={M}: {len(pf)} points")
    done = set()
    if csv.exists():
        d = pd.read_csv(csv)
        d = d[d.status == "ok"]
        done = set(zip(d.problem, d.M, d.algorithm, d.seed))
    todo = [t for t in tasks if (t[1], t[2], t[3], t[4]) not in done]
    print(f"{a.group}: {len(todo)} runs to do ({len(tasks) - len(todo)} done), {a.n_jobs} workers", flush=True)
    t0, buf, n = time.time(), [], 0
    with mp.Pool(a.n_jobs, maxtasksperchild=20) as pool:
        for row in pool.imap_unordered(run, todo):
            buf.append(row); n += 1
            if row["status"] != "ok":
                print(f"  {row['problem']} M={row['M']} {row['algorithm']} s{row['seed']}: {row['error']}", flush=True)
            if len(buf) >= 20 or n == len(todo):
                pd.DataFrame(buf, columns=COLS).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                buf = []
                el = (time.time() - t0) / 60
                print(f"[{n}/{len(todo)}] {el:.1f} min, about {el / n * (len(todo) - n):.0f} min left; "
                      f"last {row['problem']}/M{row['M']}/{row['algorithm']}/s{row['seed']} {row['status']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
