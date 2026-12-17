"""Are the true fronts and the runs themselves identical across processes?"""
import hashlib, multiprocessing as mp, numpy as np
from config_heldout import HELDOUT_PROBLEMS, build_problem
from config import POP_SIZE, N_ARCHIVE
from algorithms.factory import build_algorithm
from utils.common_init import shared_initial_population

h = lambda A: hashlib.sha1(np.ascontiguousarray(A, float).tobytes()).hexdigest()[:10]


def task(args):
    name, M, kind, kw, rep = args
    from pymoo.optimize import minimize
    p = build_problem(kind, kw)
    pf = p.pareto_front()
    X0 = shared_initial_population(p, POP_SIZE, 1)
    algo = build_algorithm("KOA-II-PopGuide", n_obj=M, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=1, init_X=X0)
    res = minimize(p, algo, ("n_gen", 100), seed=1, verbose=False)
    return name, rep, h(pf), len(pf), h(X0), h(res.F)


if __name__ == "__main__":
    jobs = [(n, M, k, kw, r) for (n, M, k, kw) in HELDOUT_PROBLEMS for r in (1, 2)]
    with mp.Pool(8) as pool:
        out = pool.map(task, jobs)
    print(f"{'problem':8s} {'front':>12s} {'init pop':>12s} {'final F':>12s}")
    for n, *_ in HELDOUT_PROBLEMS:
        a, b = [o for o in out if o[0] == n]
        same = lambda i: "same" if a[i] == b[i] else f"DIFF ({a[i]} / {b[i]})"
        print(f"{n:8s} {same(2):>12s} {same(4):>12s} {same(5):>12s}   front points {a[3]} / {b[3]}")
