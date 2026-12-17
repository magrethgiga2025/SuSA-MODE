"""Guard for a division by zero in pymoo 0.6.1.6 AGE-MOEA-II (age2.py).
A first-front point equal to the ideal point has L_p norm 0 in project_on_manifold,
and the numba code raises ZeroDivisionError. The original function runs first; only
if it raises is the same computation repeated in NumPy with that point left at the
origin. Runs that never failed are unchanged.  Self-test: python -m utils.agemoea_safe"""
import numpy as np
from pymoo.algorithms.moo import age2

_SURV = age2.AGEMOEA2Survival      # AGE-MOEA-II's own class (not AGEMOEASurvival)
if "pairwise_distances" not in vars(_SURV):
    raise ImportError("AGEMOEA2Survival.pairwise_distances not found")
_orig = vars(_SURV)["pairwise_distances"]
_orig = _orig.__func__ if isinstance(_orig, staticmethod) else _orig


def _project(point, p):
    pos = point[point > 0]
    dist = np.sum(pos ** p) ** (1.0 / p) if pos.size else 0.0
    if dist == 0:
        return point.copy()
    return point * (1.0 / dist)


def numpy_pairwise_distances(front, p):
    m, n = front.shape
    proj = np.array([_project(front[i], p) for i in range(m)])
    d = np.zeros((m, m))
    if 0.95 < p < 1.05:
        for r in range(m - 1):
            for c in range(r + 1, m):
                d[r, c] = np.sum(np.abs(proj[r] - proj[c]) ** 2) ** 0.5
    else:
        for r in range(m - 1):
            for c in range(r + 1, m):
                mid = _project(proj[r] * 0.5 + proj[c] * 0.5, p)
                d[r, c] = (np.sum(np.abs(proj[r] - mid) ** 2) ** 0.5
                           + np.sum(np.abs(proj[c] - mid) ** 2) ** 0.5)
    return d + d.T


def safe_pairwise_distances(front, p):
    try:
        return _orig(front, p)
    except ZeroDivisionError:
        return numpy_pairwise_distances(np.asarray(front, float), float(p))


setattr(_SURV, "pairwise_distances", staticmethod(safe_pairwise_distances))

if __name__ == "__main__":
    print("patched class:", _SURV.__name__)
    rng = np.random.default_rng(0)
    worst = 0.0
    for p in (0.5, 1.0, 2.0, 3.7):
        for _ in range(20):
            F = rng.random((int(rng.integers(3, 30)), int(rng.integers(2, 5)))) + 1e-3
            worst = max(worst, float(np.max(np.abs(_orig(F, p) - numpy_pairwise_distances(F, p)))))
    print(f"max |original - NumPy replica| on valid fronts: {worst:.2e}")
    print("REPLICA OK" if worst < 1e-9 else "REPLICA DIFFERS")
    Z = np.vstack([np.zeros(2), rng.random((5, 2))])
    try:
        _orig(Z, 2.0); print("original did not fail on a zero point")
    except ZeroDivisionError:
        print("original fails on a zero point (expected)")
    print("patched result finite:", bool(np.isfinite(safe_pairwise_distances(Z, 2.0)).all()))
