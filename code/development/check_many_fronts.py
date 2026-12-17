import hashlib, multiprocessing as mp, numpy as np
from utils.many_objective import build_many_objective_problem, many_objective_pareto_front

h = lambda A: hashlib.sha1(np.ascontiguousarray(A, float).tobytes()).hexdigest()[:10]
CASES = [(n, M) for n in ("DTLZ2", "DTLZ7", "WFG4", "MaF4") for M in (3, 5, 8, 10)]


def job(c):
    n, M = c
    p = build_many_objective_problem(n, M); p = p[0] if isinstance(p, tuple) else p
    return c, h(many_objective_pareto_front(p, n, M, n_points=1000))


if __name__ == "__main__":
    with mp.Pool(4) as pool: a = dict(pool.map(job, CASES))
    with mp.Pool(4) as pool: b = dict(pool.map(job, CASES))
    for n, M in CASES:
        p = build_many_objective_problem(n, M); p = p[0] if isinstance(p, tuple) else p
        pf = np.asarray(many_objective_pareto_front(p, n, M, n_points=1000), float)
        extra = ""
        if n == "WFG4":
            S = 2 * np.arange(1, M + 1)
            extra = f"  sphere residual {np.abs(((pf / S) ** 2).sum(1) - 1).max():.1e}  max {pf.max(0).round(3).tolist()}"
        print(f"{n:6s} M={M:2d}  {'same' if a[(n, M)] == b[(n, M)] else 'DIFFERENT':9s}  points {len(pf):5d}{extra}")
