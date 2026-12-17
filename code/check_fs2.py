"""Checks before the pilot: data, leak-free protocol, AFFG properties and timing."""
import time
import numpy as np
from fs2_data import CURRENT, HIGHDIM, PILOT, load_raw
from fs2_problem import FS2Problem, Prep, sparse_init, decode

print("== datasets (raw, missing values kept) ==")
for name in CURRENT + HIGHDIM + PILOT:
    try:
        X, y = load_raw(name)
        print(f"  {name:12s} n={X.shape[0]:5d} D={X.shape[1]:6d} C={len(np.unique(y)):3d} "
              f"missing={int(np.isnan(X).sum()):5d} min_class={np.bincount(y).min()}")
    except Exception as e:
        print(f"  {name:12s} NOT AVAILABLE: {e}")

print("\n== leak-free protocol (Arrhythmia has missing values) ==")
for name in ("Arrhythmia", "Wine"):
    try:
        fs = FS2Problem(name, seed=1)
        n_tr, n_te = len(fs.Xtr_raw), len(fs.Xte_raw)
        sizes = [len(Xa) for Xa, *_ in fs.folds]
        mu_fold = Prep(fs.Xtr_raw).mu
        print(f"  {name}: outer split {n_tr}/{n_te}; {len(fs.folds)} inner folds with {sizes} training rows; "
              f"missing values in raw data: {int(np.isnan(fs.Xtr_raw).sum() + np.isnan(fs.Xte_raw).sum())}; "
              f"imputation means differ between whole data and training set: "
              f"{not np.allclose(np.nan_to_num(Prep(np.vstack([fs.Xtr_raw, fs.Xte_raw])).mu), np.nan_to_num(mu_fold))}")
        X0 = sparse_init(fs.n_var, 100, 1)
        sz = (X0 > 0.5).sum(1)
        print(f"  sparse start: subset sizes {sz.min()}..{sz.max()} (D = {fs.n_var}); same start for seed 1 twice: "
              f"{np.array_equal(X0, sparse_init(fs.n_var, 100, 1))}")
        t = time.time(); fs.evaluate(X0[:20]); dt = (time.time() - t) / 20
        print(f"  {dt * 1000:.1f} ms per evaluation -> about {dt * 1e4 / 60:.1f} min per run of 10,000 evaluations")
    except Exception as e:
        print(f"  {name}: FAILED {e}")

print("\n== timing on the pilot datasets ==")
for name in PILOT:
    try:
        fs = FS2Problem(name, seed=1); X0 = sparse_init(fs.n_var, 100, 1)
        t = time.time(); fs.evaluate(X0[:20]); dt = (time.time() - t) / 20
        print(f"  {name:12s} {dt * 1000:6.1f} ms/eval -> about {dt * 1e4 / 60:5.1f} min per run")
    except Exception as e:
        print(f"  {name}: FAILED {e}")

print("\n== one short AFFG run (Wine, 10 generations) ==")
from pymoo.optimize import minimize
from algorithms.factory import build_algorithm
from fs2_problem import as_pymoo
fs = FS2Problem("Wine", 1)
for alg in ("SuSA-MODE", "SuSA-MODE+AFFG-filter-sc-0.1-0.1", "SuSA-MODE+AFFG-pbil-raw-0.2-0.1"):
    a = build_algorithm(alg, n_obj=2, pop_size=100, n_archive=120, seed=1, init_X=sparse_init(fs.n_var, 100, 1))
    r = minimize(as_pymoo(fs), a, ("n_gen", 10), seed=1)
    t = getattr(r.algorithm, "affg", None)
    print(f"  {alg:34s} evals {r.algorithm.evaluator.n_eval}  "
          + (f"eff_n {t.trace['eff_n'][0]:.1f} -> {t.trace['eff_n'][-1]:.1f}  acc_on {np.nanmean(t.trace['acc_on']):.2f}" if t else "no AFFG"))
print("\nCHECK DONE")
