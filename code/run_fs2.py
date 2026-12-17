"""
Leak-free feature-selection runs (revision points 12-15). Restartable.

  python -u run_fs2.py pilot --n-jobs 60      # point 14: AFFG design on the 4 pilot datasets
  python -u run_fs2.py main  --n-jobs 60      # point 15: E6-E8 on the 13 current + 8 high-dimensional datasets
Output: results/fs2_<group>.csv (one row per run) and results/fs2_<group>/<dataset>/<alg>/s<seed>.npz
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # one thread per worker: 60 workers x many BLAS threads overloads the server
import argparse, itertools, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd

from config import POP_SIZE, N_ARCHIVE
from fs2_data import PILOT, CURRENT, HIGHDIM
from fs2_problem import FS2Problem, as_pymoo, sparse_init, final_front
from fs2_metrics import hv2d, nd2, knee_index

N_GEN_FS, N_RUNS = 100, 30          # 100 x 100 = 10,000 classifier evaluations per run
RES = Path(__file__).resolve().parent / "results"


def pilot_configs():
    c = ["SuSA-MODE"]
    for f, r, a in itertools.product(("sc", "raw", "band"), (0.05, 0.1, 0.2), (0.05, 0.1, 0.2)):
        c.append(f"SuSA-MODE+AFFG-filter-{f}-{r}-{a}")
    for f, r in itertools.product(("sc", "raw", "band"), (0.05, 0.1, 0.2)):
        c.append(f"SuSA-MODE+AFFG-pbil-{f}-{r}-0.1")            # a_min unused by pbil
    return c


CHOSEN_AFFG = "SuSA-MODE+AFFG-filter-band-0.2-0.1"     # pilot choice, commit b76937e (fs2_pilot_choice.txt)
MAIN_CONFIGS = ["SuSA-MODE", CHOSEN_AFFG,
                CHOSEN_AFFG + "-population", CHOSEN_AFFG + "-shuffled",   # AFFG controls
                "SuSA-MODE-DEonly", "SuSA-MODE-SBXonly",                    # operator controls
                "NSGA-II", "GDE3", "SMS-EMOA", "SparseEA", "SparseEA-SI"]
GROUPS = {"pilot": (PILOT, pilot_configs()), "main": (HIGHDIM + CURRENT, MAIN_CONFIGS)}
VOTE_TOP = 200                       # length of the saved post-hoc vote ranking


def vote_ranking(masks):
    """Post-hoc voting over one run's final front: size-corrected feature frequency
    q_j = sum_S I(j in S)/|S| / sum_S 1/|S| (the AFFG model, applied once after the run).
    Returns the features ordered by q (ties: raw frequency, then index)."""
    w = 1.0 / masks.sum(1)
    q = (masks * w[:, None]).sum(0) / w.sum()
    raw = masks.mean(0)
    return np.lexsort((np.arange(masks.shape[1]), -raw, -q))


def run(task):
    group, ds, alg, seed = task
    out = RES / f"fs2_{group}" / ds / alg.replace("/", "_") / f"s{seed:02d}.npz"
    row = dict(group=group, dataset=ds, algorithm=alg, seed=seed, status="error", error="")
    t0 = time.time()
    try:
        from pymoo.optimize import minimize
        from algorithms.factory import build_algorithm
        fs = FS2Problem(ds, seed)
        X0 = sparse_init(fs.n_var, POP_SIZE, seed)
        if alg.startswith("SparseEA"):
            from algorithms.sparseea import run_sparseea
            Xfin, tr = run_sparseea(fs, seed, N=POP_SIZE, n_gen=N_GEN_FS,
                                    init_X=X0 if alg == "SparseEA-SI" else None)
            Xfin = Xfin.astype(float)
        else:
            algo = build_algorithm(alg, n_obj=2, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=seed,
                                   init_X=X0)
            res = minimize(as_pymoo(fs), algo, ("n_gen", N_GEN_FS), seed=seed, verbose=False)
            Xfin = res.pop.get("X")
            tr = getattr(res.algorithm, "affg", None)
            tr = tr.trace if tr is not None else {}
        n_evals = int(fs.n_evals)
        masks, F = final_front(fs, Xfin)
        test_err = fs.test_errors(masks)
        Ft = np.column_stack([F[:, 0], test_err])
        kn = knee_index(F)
        extra = {}
        if group != "pilot":
            ks = int(masks[kn].sum())
            vr = vote_ranking(masks)
            vm = np.zeros((1, fs.n_var), bool); vm[0, vr[:ks]] = True
            extra = dict(vote_rank=vr[:VOTE_TOP])
            row.update(knee_test_err_svm=fs.test_errors(masks[kn:kn + 1], "svm")[0],
                       knee_test_err_rf=fs.test_errors(masks[kn:kn + 1], "rf")[0],
                       vote_train_err=fs.cv_error(vm[0]),
                       vote_test_err=fs.test_errors(vm)[0],
                       vote_test_err_svm=fs.test_errors(vm, "svm")[0],
                       vote_test_err_rf=fs.test_errors(vm, "rf")[0],
                       n_score_evals=tr.get("n_score_evals", 0))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, masks=np.packbits(masks, axis=1), D=fs.n_var, F_train=F,
                            test_err=test_err, **extra,
                            **{k: np.asarray(v) for k, v in tr.items()})
        row.update(D=fs.n_var, n_front=len(F), train_HV=hv2d(F), test_HV=hv2d(Ft[nd2(Ft)]),
                   knee_size=int(masks[kn].sum()), knee_train_err=F[kn, 1], knee_test_err=test_err[kn],
                   n_evals=n_evals,
                   eff_n_final=tr["eff_n"][-1] if tr.get("eff_n") else np.nan,
                   acc_on=np.nanmean(tr["acc_on"]) if tr.get("acc_on") else np.nan,
                   acc_off=np.nanmean(tr["acc_off"]) if tr.get("acc_off") else np.nan,
                   status="ok")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        (RES / "logs").mkdir(exist_ok=True)
        (RES / "logs" / f"fs2_{group}_{ds}_{alg}_{seed}.log").write_text(traceback.format_exc())
    row["wall_seconds"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=list(GROUPS))
    ap.add_argument("--n-jobs", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--datasets", nargs="+"); ap.add_argument("--algorithms", nargs="+")
    ap.add_argument("--seeds", type=int, default=N_RUNS)
    a = ap.parse_args()
    dss, algs = GROUPS[a.group]
    dss, algs = a.datasets or dss, a.algorithms or algs
    out = RES / f"fs2_{a.group}.csv"
    done = set()
    if out.exists():
        d = pd.read_csv(out); d = d[d.status == "ok"]
        done = set(zip(d.dataset, d.algorithm, d.seed))
    # large datasets first, so the slowest runs start early
    tasks = [(a.group, ds, alg, s) for ds in dss for s in range(1, a.seeds + 1) for alg in algs
             if (ds, alg, s) not in done]
    print(f"{a.group}: {len(tasks)} runs to do ({len(done)} done), {a.n_jobs} workers", flush=True)
    buf, n, t0 = [], 0, time.time()
    with mp.Pool(a.n_jobs, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(run, tasks):
            buf.append(r); n += 1
            if len(buf) >= 20 or n == len(tasks):
                pd.DataFrame(buf).to_csv(out, mode="a", header=not out.exists(), index=False); buf = []
                el = (time.time() - t0) / 60
                print(f"[{n}/{len(tasks)}] {el:.1f} min, about {el / n * (len(tasks) - n):.0f} min left; "
                      f"last {r['dataset']}/{r['algorithm']}/s{r['seed']} {r['status']}", flush=True)
    print("Done:", out)


if __name__ == "__main__":
    main()
