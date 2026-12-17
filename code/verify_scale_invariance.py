"""
Point 4 / point 8 check on real runs: is a whole run unchanged when objectives are rescaled?

For each problem, the frozen core is run on f and on (a_1 f_1, ..., a_M f_M) with the
same seed and initial population, once with pymoo's normaliser and once with the
scale-free one. Reported per run: the first generation in which the populations differ
(decision vectors compared exactly) and whether the final populations are identical.

Factor sets: powers of two (exact arithmetic -> scale-free must be bit-identical),
and (1, 1000[, 1e-3]) (general factors -> pymoo usually diverges).
Usage:  python verify_scale_invariance.py [n_gen]
"""
import sys
import numpy as np
from pymoo.core.problem import Problem
from config import build_problem, PROBLEMS, POP_SIZE, N_ARCHIVE
from algorithms.factory import build_algorithm
from utils.common_init import shared_initial_population

N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 100
PROBS = ["ZDT1", "ZDT3", "DTLZ2", "DTLZ7", "WFG4"]


class Scaled(Problem):
    def __init__(self, inner, a):
        super().__init__(n_var=inner.n_var, n_obj=inner.n_obj, xl=inner.xl, xu=inner.xu)
        self.inner, self.a = inner, np.asarray(a, float)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.inner.evaluate(x, return_values_of=["F"]) * self.a


def trajectory(problem, name, M, seed, init_X):
    algo = build_algorithm(name, n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE,
                           seed=seed, init_X=init_X)
    algo.setup(problem, termination=("n_gen", N_GEN), seed=seed, verbose=False)
    traj = []
    while algo.has_next():
        algo.next()
        traj.append(algo.pop.get("X").copy())
    return traj


def first_difference(t1, t2):
    for g, (a, b) in enumerate(zip(t1, t2)):
        if a.shape != b.shape or not np.array_equal(a, b):
            return g
    return None


rows = []
for name, M, kind, kw in PROBLEMS:
    if name not in PROBS:
        continue
    p = build_problem(kind, kw)
    pow2 = 2.0 ** np.array([0, 10, -7, 5, 3][:M])
    gen = np.array([1, 1000, 1e-3, 1, 1][:M])
    for seed in (1, 2, 3):
        init_X = shared_initial_population(p, POP_SIZE, seed)
        for alg in ("KOA-II-PopGuide", "KOA-II-PopGuide-SF"):
            base = trajectory(p, alg, M, seed, init_X)
            for label, a in (("2^k", pow2), ("1e3", gen)):
                g = first_difference(base, trajectory(Scaled(p, a), alg, M, seed, init_X))
                rows.append((name, seed, alg, label, "identical" if g is None else f"differs from gen {g}"))
                print(f"{name:6s} seed {seed}  {alg:20s} factors {label:4s} -> {rows[-1][-1]}", flush=True)

sf_pow2 = [r for r in rows if r[2].endswith("-SF") and r[3] == "2^k"]
ok = all(r[-1] == "identical" for r in sf_pow2)
print("\nscale-free + power-of-two factors bit-identical in all runs:", ok)
for alg in ("KOA-II-PopGuide", "KOA-II-PopGuide-SF"):
    for lab in ("2^k", "1e3"):
        n = sum(r[2] == alg and r[3] == lab and r[-1] == "identical" for r in rows)
        t = sum(r[2] == alg and r[3] == lab for r in rows)
        print(f"  {alg:20s} factors {lab:4s}: {n}/{t} runs identical")
