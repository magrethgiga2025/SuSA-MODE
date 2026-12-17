"""Quick check (run first): every held-out problem builds, evaluates, and has a
reference front. Usage (from code/): python check_heldout_problems.py"""
import numpy as np
from config_heldout import HELDOUT_PROBLEMS, build_problem
ok = True
for name, M, kind, kw in HELDOUT_PROBLEMS:
    try:
        p = build_problem(kind, kw)
        X = np.random.default_rng(0).uniform(p.xl, p.xu, (5, p.n_var))
        F = p.evaluate(X)
        pf = p.pareto_front()
        print(f"{name:7s} D={p.n_var:3d} M={p.n_obj}  F ok  front points={len(pf)}  "
              f"front min={np.round(pf.min(0), 3)} max={np.round(pf.max(0), 3)}")
    except Exception as e:
        ok = False
        print(f"{name:7s} PROBLEM: {type(e).__name__}: {e}")
print("ALL OK" if ok else "Send this output to fix the failing problem(s).")
