"""Builds the fixed fronts and checks them before any rerun."""
import hashlib, inspect, multiprocessing as mp, numpy as np
from config import PROBLEMS, build_problem as bp_main
from config_heldout import HELDOUT_PROBLEMS, build_problem as bp_held
from utils.fixed_fronts import wfg_front, is_wfg, get_front, FRONT_DIR
from run_heldout import igd_plus

h = lambda A: hashlib.sha1(np.ascontiguousarray(A, float).tobytes()).hexdigest()[:10]
ALL = [(s, bp_main) for s in PROBLEMS] + [(s, bp_held) for s in HELDOUT_PROBLEMS]


def pymoo_front_hash(i):
    (name, M, kind, kw), bp = ALL[i]
    return name, h(bp(kind, kw).pareto_front())


if __name__ == "__main__":
    from pymoo.problems.many import wfg
    print("pymoo WFG has _positional_to_optimal:", hasattr(wfg.WFG, "_positional_to_optimal"))
    with mp.Pool(4) as pool:
        r1 = pool.map(pymoo_front_hash, range(len(ALL)))
    with mp.Pool(4) as pool:
        r2 = pool.map(pymoo_front_hash, range(len(ALL)))
    print("\nproblem   pymoo front same in two processes?   fixed front: points, check")
    for ((name, M, kind, kw), bp), a, b in zip(ALL, r1, r2):
        p = bp(kind, kw)
        line = f"{name:8s}  {'same' if a[1] == b[1] else 'DIFFERENT':>9s}"
        if is_wfg(p):
            A, B = wfg_front(p), wfg_front(p)
            rnd = np.asarray(p.pareto_front(), float)
            nn = lambda P, Q: np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)).min(1)
            d = nn(rnd, A)                                  # pymoo point -> nearest fixed point
            sub = A[np.random.default_rng(0).choice(len(A), min(1500, len(A)), replace=False)]
            D = np.sqrt(((sub[:, None] - A[None]) ** 2).sum(-1)); D[D == 0] = np.inf
            spacing = np.median(D.min(1))
            line += (f"   {len(A):5d} pts  deterministic={np.array_equal(A, B)}  "
                     f"pymoo->fixed mean {d.mean():.3g} max {d.max():.3g}  (fixed spacing {spacing:.3g})")
            tol = 1e-9
            dom = np.mean([((A <= r + tol).all(1) & (A < r - tol).any(1)).any() for r in rnd])
            line += f"  pymoo pts dominated by fixed front {100 * dom:.0f}%"
            if type(p).__name__.upper() in ("WFG4", "WFG5", "WFG6", "WFG7", "WFG8", "WFG9"):
                S = 2 * np.arange(1, M + 1)
                line += f"  sphere residual of pymoo pts {np.abs(((rnd / S) ** 2).sum(1) - 1).max():.1e}"
        print(line, flush=True)
    print("\nwriting fixed fronts to", FRONT_DIR)
    import shutil; shutil.rmtree(FRONT_DIR, ignore_errors=True)
    for (name, M, kind, kw), bp in ALL:
        get_front(name, bp(kind, kw))
    print("done")
