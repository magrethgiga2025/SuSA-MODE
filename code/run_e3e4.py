"""
E3 (revision point 7): success signals.   E4 (revision point 8): objective rescaling.
Rules: PREREGISTRATION_E3_E4.md. Restartable (finished rows are skipped).

  python -u run_e3e4.py e3 --n-jobs 60     -> results/e3_raw.csv  (+ results/e3_F/)
  python -u run_e3e4.py e4 --n-jobs 60     -> results/e4_raw.csv  (+ results/e4_X/, results/e4_trace/)
"""
import argparse, hashlib, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd

from config import PROBLEMS, POP_SIZE, N_ARCHIVE, N_GEN, N_RUNS, build_problem
from algorithms.factory import build_algorithm
from utils.metrics import compute_all_metrics, compute_reference_point
from utils.fixed_fronts import get_front, prewarm_fronts
from utils.common_init import shared_initial_population
from utils.scaled_problem import Scaled, factors
from run_heldout import igd_plus

RES = Path(__file__).resolve().parent / "results"
E3_ALGS = ["SuSA-MODE", "SuSA-MODE-PD", "SuSA-MODE-PND", "SuSA-MODE-ARC",
           "SuSA-MODE-TCHraw", "SuSA-MODE-TCHnorm", "SuSA-MODE-THIN", "SuSA-MODE-FIX"]
E4_ALGS = ["SuSA-MODE", "SuSA-MODE-pymoo", "SuSA-MODE-PD", "SuSA-MODE-TCHraw",
           "SuSA-MODE-TCHnorm", "SuSA-MODE-FIX"]
E4_PROBLEMS = ["ZDT1", "ZDT3", "DTLZ2", "DTLZ7", "WFG4", "WFG6"]
E4_SCALES = ["none", "pow2", "gen"]
SPEC = {p[0]: p for p in PROBLEMS}
h8 = lambda A: hashlib.sha1(np.ascontiguousarray(A, float).tobytes()).hexdigest()[:12]


def mean_trace(tr, k):
    v = np.asarray(tr.get(k, []), float)
    return float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan


def run(task):
    exp, name, alg, seed, scale = task
    _, M, kind, kw = SPEC[name]
    t0 = time.time()
    row = dict(exp=exp, problem=name, algorithm=alg, seed=seed, scale=scale, status="error", error="")
    try:
        base = build_problem(kind, kw)
        a = factors(scale, M)
        prob = base if scale == "none" else Scaled(base, a)
        pf = get_front(name, base)
        ref = compute_reference_point(pf)
        X0 = shared_initial_population(base, POP_SIZE, seed)
        algo = build_algorithm(alg, n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=seed, init_X=X0)
        algo.setup(prob, termination=("n_gen", N_GEN), seed=seed, verbose=False)
        hashes = []
        while algo.has_next():
            algo.next()
            if exp == "e4":
                hashes.append(h8(algo.pop.get("X")))
        algo._set_optimum()
        F = algo.opt.get("F") / a                      # back to the unscaled objectives
        X = algo.opt.get("X")
        m = compute_all_metrics(F, pf, ref)
        tr = getattr(algo, "trace", {})
        row.update(HV=m["HV"], IGD=m["IGD"], IGDplus=igd_plus(F, pf), n_solutions=len(F),
                   n_eval=int(algo.evaluator.n_eval), final_hash=h8(algo.pop.get("X")),
                   succ_G=mean_trace(tr, "succ_G"), succ_S=mean_trace(tr, "succ_S"),
                   surv_G=mean_trace(tr, "surv_G"), surv_S=mean_trace(tr, "surv_S"),
                   pdom_G=mean_trace(tr, "pdom_G"), pdom_S=mean_trace(tr, "pdom_S"),
                   p_G_final=tr["p_G"][-1] if tr.get("p_G") else np.nan,
                   MF_final=tr["MF"][-1] if tr.get("MF") else np.nan,
                   MCR_final=tr["MCR"][-1] if tr.get("MCR") else np.nan, status="ok")
        tag = f"{name}__{alg}__{seed}__{scale}"
        d = RES / f"{exp}_F"; d.mkdir(exist_ok=True); np.save(d / f"{tag}.npy", F)
        if exp == "e4":
            d = RES / "e4_trace"; d.mkdir(exist_ok=True)
            np.save(d / f"{tag}.npy", np.array(hashes))
            d = RES / "e4_X"; d.mkdir(exist_ok=True); np.save(d / f"{tag}.npy", X)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        (RES / "logs").mkdir(exist_ok=True)
        (RES / "logs" / f"{exp}_{name}_{alg}_{seed}_{scale}.log").write_text(traceback.format_exc())
    row["wall_seconds"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["e3", "e4"])
    ap.add_argument("--n-jobs", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--problems", nargs="+")
    ap.add_argument("--algorithms", nargs="+")
    ap.add_argument("--seeds", type=int, default=N_RUNS)
    a = ap.parse_args()
    out = RES / f"{a.exp}_raw.csv"
    if a.exp == "e3":
        probs, algs, scales = [p[0] for p in PROBLEMS], E3_ALGS, ["none"]
    else:
        probs, algs, scales = E4_PROBLEMS, E4_ALGS, E4_SCALES
    probs, algs = a.problems or probs, a.algorithms or algs
    prewarm_fronts([SPEC[p] for p in probs], build_problem)
    done = set()
    if out.exists():
        d = pd.read_csv(out)
        done = set(zip(d.problem, d.algorithm, d.seed, d.scale))
    tasks = [(a.exp, p, g, s, sc) for p in probs for g in algs for s in range(1, a.seeds + 1)
             for sc in scales if (p, g, s, sc) not in done]
    print(f"{a.exp}: {len(tasks)} runs to do ({len(done)} done), {a.n_jobs} workers", flush=True)
    buf, n, t0 = [], 0, time.time()
    with mp.Pool(a.n_jobs) as pool:
        for r in pool.imap_unordered(run, tasks):
            buf.append(r); n += 1
            if len(buf) >= 20 or n == len(tasks):
                pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False); buf = []
                print(f"[{n}/{len(tasks)}] {(time.time()-t0)/60:.1f} min  last={r['problem']}/{r['algorithm']}/s{r['seed']}/{r['scale']} {r['status']}", flush=True)
    print("Done:", out)


if __name__ == "__main__":
    main()
