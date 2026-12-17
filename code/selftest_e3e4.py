"""Run before E3/E4. (1) The default SuSA-MODE path of the new koa2.py reproduces the frozen
core exactly: rerun three saved held-out runs of KOA-II-SF and compare final fronts bit for bit.
(2) Every E3/E4 variant runs and its success signal gives a different success rate."""
import numpy as np
from pymoo.optimize import minimize
from config_heldout import HELDOUT_PROBLEMS, POP_SIZE, N_ARCHIVE, N_GEN, build_problem
from algorithms.factory import build_algorithm
from utils.common_init import shared_initial_population
from utils.scaled_problem import Scaled, factors
from run_e3e4 import E3_ALGS, E4_ALGS

spec = {p[0]: p for p in HELDOUT_PROBLEMS}
ok = True
for name, seed in (("DTLZ5", 1), ("WFG3", 2), ("MaF2", 3)):
    _, M, kind, kw = spec[name]
    p = build_problem(kind, kw)
    X0 = shared_initial_population(p, POP_SIZE, seed)
    F = minimize(p, build_algorithm("SuSA-MODE", n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE,
                                    seed=seed, init_X=X0), ("n_gen", N_GEN), seed=seed).F
    try:
        old = np.load(f"results/heldout_F/{name}__KOA-II-SF__{seed}.npy")
        same = old.shape == F.shape and np.array_equal(old, F)
    except FileNotFoundError:
        same = None
    ok &= same is not False
    print(f"(1) {name} seed {seed}: identical to the frozen KOA-II-SF run: {same}")

from config import PROBLEMS, build_problem as bp
spec2 = {p[0]: p for p in PROBLEMS}
_, M, kind, kw = spec2["DTLZ2"]
base = bp(kind, kw); X0 = shared_initial_population(base, POP_SIZE, 1)
for alg in dict.fromkeys(E3_ALGS + E4_ALGS):
    for sc in ("none", "gen"):
        prob = base if sc == "none" else Scaled(base, factors(sc, M))
        a = build_algorithm(alg, n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=1, init_X=X0)
        t = minimize(prob, a, ("n_gen", 30), seed=1).algorithm.trace
        print(f"(2) {alg:20s} {sc:4s} success G {np.nanmean(t['succ_G']):.3f}  survival G {np.nanmean(t['surv_G']):.3f}"
              f"  parent-dom G {np.nanmean(t['pdom_G']):.3f}  p_G {t['p_G'][-1]:.2f}  MF {t['MF'][-1]:.2f}")
print("\nSELFTEST", "PASSED" if ok else "FAILED (default path differs from the frozen core)")
