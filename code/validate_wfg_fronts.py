"""Independent check of the fixed WFG1-3 fronts against REAL evaluations of pymoo's problem.
Pareto-optimal decision vectors (pymoo's _positional_to_optimal, 60000 position samples,
half of them drawn as U^50 to undo WFG1's power-0.02 bias) are evaluated with pymoo and
filtered to their non-dominated set R. If the fixed front A is the true front, then
  (1) no point of A is dominated by a real point      (A is not too pessimistic),
  (2) no real point of R is dominated by A             (A is not unattainable),
  (3) R lies on A (small distance R -> A).
Also reports how many of pymoo's own front points are dominated by real points."""
import numpy as np
from config import PROBLEMS, build_problem as bp_main
from config_heldout import HELDOUT_PROBLEMS, build_problem as bp_held
from utils.fixed_fronts import wfg_front, _nondominated

TOL = 1e-6


def dominated_by(P, Q):            # share of points of P dominated by some point of Q
    out = []
    for i in range(0, len(P), 500):
        c = P[i:i + 500]
        out.append(((Q[None] <= c[:, None] + TOL).all(-1) & (Q[None] < c[:, None] - TOL).any(-1)).any(1))
    return float(np.concatenate(out).mean())


def nearest(P, Q):
    return np.concatenate([np.sqrt(((P[i:i + 500, None] - Q[None]) ** 2).sum(-1)).min(1)
                           for i in range(0, len(P), 500)])


rng = np.random.default_rng(7)
for (name, M, kind, kw), bp in [(s, bp_main) for s in PROBLEMS] + [(s, bp_held) for s in HELDOUT_PROBLEMS]:
    if name not in ("WFG1", "WFG2", "WFG3"):
        continue
    p = bp(kind, kw)
    K = np.vstack([rng.random((5000, p.k)), rng.random((5000, p.k)) ** 50])
    R = _nondominated(np.unique(p.evaluate(p._positional_to_optimal(K), return_values_of=["F"]), axis=0))
    A = wfg_front(p)
    pf = np.asarray(p.pareto_front(), float)
    d = nearest(R, A)
    print(f"{name}: real non-dominated points {len(R)}, fixed front {len(A)}")
    print(f"   (1) fixed points dominated by real points : {100 * dominated_by(A, R):.2f}%")
    print(f"   (2) real points dominated by fixed front  : {100 * dominated_by(R, A):.2f}%")
    print(f"   (3) real -> fixed distance mean {d.mean():.4f}  max {d.max():.4f}")
    print(f"   pymoo's own front points dominated by real points: {100 * dominated_by(pf, R):.0f}%")
