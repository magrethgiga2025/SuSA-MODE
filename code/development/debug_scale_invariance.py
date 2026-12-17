"""Finds the first quantity that differs between a run on f and a run on a*f (lock-step)."""
import numpy as np
from verify_scale_invariance import Scaled
from config import build_problem, PROBLEMS, POP_SIZE, N_ARCHIVE
from algorithms.factory import build_algorithm
from utils.common_init import shared_initial_population


def make(problem, name, M, seed, init_X):
    a = build_algorithm(name, n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=seed, init_X=init_X)
    a.setup(problem, termination=("n_gen", 6), seed=seed, verbose=False)
    return a


def state(alg, scale):
    n = alg.survival.norm
    s = {"X": alg.pop.get("X"), "F/a": alg.pop.get("F") / scale,
         "ideal/a": n.ideal_point / scale, "nadir/a": n.nadir_point / scale,
         "extreme/a": n.extreme_points / scale, "niche": alg.pop.get("niche"),
         "rng": str(alg.rng.bit_generator.state["state"])}
    for k in ("p_G", "q"):
        if hasattr(alg, k): s[k] = np.atleast_1d(getattr(alg, k))
    if hasattr(alg, "memory"): s["MF"], s["MCR"] = alg.memory.MF.copy(), alg.memory.MCR.copy()
    return s


for pname in ("ZDT1", "DTLZ2"):
    name, M, kind, kw = [p for p in PROBLEMS if p[0] == pname][0]
    p = build_problem(kind, kw)
    init_X = shared_initial_population(p, POP_SIZE, 1)
    for alg in ("KOA-II-PopGuide-SF", "KOA-II-PopGuide"):
        for label, a in (("control a=1", np.ones(M)), ("2^k", 2.0 ** np.array([0, 10, -7][:M]))):
            A, B = make(p, alg, M, 1, init_X), make(Scaled(p, a), alg, M, 1, init_X)
            msg = "identical for 6 generations"
            for g in range(6):
                A.next(); B.next()
                sa, sb = state(A, np.ones(M)), state(B, a)
                bad = [k for k in sa if not (np.array_equal(sa[k], sb[k]) if k != "rng" else sa[k] == sb[k])]
                if bad:
                    msg = f"gen {g}: differs in {bad}"
                    if "F/a" in bad and "X" not in bad:
                        d = np.abs(sa['F/a'] - sb['F/a']).max(); msg += f" (max |F - F'/a| = {d:.3g})"
                    break
            print(f"{pname:6s} {alg:20s} {label:12s} -> {msg}", flush=True)
