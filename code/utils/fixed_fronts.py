"""
Fixed reference fronts (fix found on 2026-11-28).

pymoo 0.6.1.6 builds the true front of every WFG problem from randomly drawn
position parameters, so p.pareto_front() returns a different 136-point front on
each call and in each worker process. IGD, IGD+ and the HV reference point
(1.1 x maximum of the front) then contained measurement noise that differs from
run to run. The algorithms themselves are deterministic (check_repeatability.py).

get_front(name, problem) returns one fixed front per problem, saved once in
results/fronts/<name>.npy and reused by every run:
  * WFG4-WFG9 (concave, scaled sphere): exact construction, f_m = S_m u_m / ||u||
    for Das-Dennis directions u (n_partitions 99 for M = 3, i.e. 5050 points);
  * WFG1-WFG3: pymoo's own evaluations of 20000 Pareto-optimal decision vectors
    (seed 12345), non-dominated filter, thinned to an even spread (nearest point per
    Das-Dennis direction in range-normalised objectives); validated against real
    evaluations by validate_wfg_fronts.py;
  * every other problem: p.pareto_front() (already deterministic, see check_fronts.py).
Call prewarm_fronts(...) in the main process before starting a Pool.
"""
import itertools
from pathlib import Path
import numpy as np

FRONT_DIR = Path(__file__).resolve().parent.parent / "results" / "fronts"
SEED, N_DENSE = 12345, 20000
PARTS = {2: 4999, 3: 99, 4: 25, 5: 13, 6: 9, 8: 7, 10: 6}
SPHERE_WFG = {"WFG4", "WFG5", "WFG6", "WFG7", "WFG8", "WFG9"}


def is_wfg(p):
    return type(p).__name__.upper().startswith("WFG")


def _directions(M):
    from pymoo.util.ref_dirs import get_reference_directions
    return get_reference_directions("das-dennis", M, n_partitions=PARTS[M])


def _scales(p):
    return np.asarray(getattr(p, "S", 2 * np.arange(1, p.n_obj + 1)), float)


def _nondominated(F, chunk=1000):
    keep = np.ones(len(F), bool)
    for i in range(0, len(F), chunk):
        c = F[i:i + chunk]
        dom = ((F[None] <= c[:, None]).all(-1) & (F[None] < c[:, None]).any(-1)).any(1)
        keep[i:i + chunk] = ~dom
    return F[keep]


def _thin(F, W):
    z, n = F.min(0), F.max(0)
    Fn = (F - z) / np.where(n > z, n - z, 1.0)
    U = W / np.linalg.norm(W, axis=1, keepdims=True)
    sel = set()
    for i in range(0, len(U), 500):
        proj = Fn @ U[i:i + 500].T
        sel.update(np.argmin((Fn ** 2).sum(1)[:, None] - proj ** 2, axis=0).tolist())
    return F[sorted(sel)]


def wfg_front(p, n=10000, seed=SEED):
    """WFG4-9: exact scaled sphere on Das-Dennis directions (pymoo's points lie on it to
    1e-14). WFG1-3: pymoo's OWN evaluations of Pareto-optimal decision vectors
    (_positional_to_optimal), so the front matches the problem exactly as implemented:
    all 2^k corners, n uniform position samples and n samples U^50 (to cover the region
    that WFG1's power-0.02 transformation compresses), seed 12345, non-dominated filter
    (removes WFG2's dominated pieces), thinned to the nearest point per Das-Dennis
    direction (degenerate WFG3: evenly spaced along the front if too few remain)."""
    M, name = p.n_obj, type(p).__name__.upper()
    S, W = _scales(p), _directions(M)
    if name in SPHERE_WFG:
        return S * W / np.linalg.norm(W, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=p.k)))
    K = np.vstack([corners, rng.random((n, p.k)), rng.random((n, p.k)) ** 50])
    F = p.evaluate(p._positional_to_optimal(K), return_values_of=["F"])
    F = _nondominated(np.unique(F, axis=0))
    T = _thin(F, W)
    if len(T) >= 1000:
        return T
    order = np.lexsort(F.T[::-1])
    return F[order[np.unique(np.linspace(0, len(F) - 1, min(5000, len(F))).astype(int))]]


def get_front(name, p):
    f = FRONT_DIR / f"{name}.npy"
    if f.exists():
        return np.load(f)
    pf = wfg_front(p) if is_wfg(p) else np.asarray(p.pareto_front(), float)
    FRONT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npy")
    np.save(tmp, pf)
    tmp.replace(f)
    return pf


def prewarm_fronts(specs, build_problem):
    for name, M, kind, kw in specs:
        pf = get_front(name, build_problem(kind, kw))
        print(f"  front {name:8s} {len(pf):6d} points  -> {FRONT_DIR / (name + '.npy')}")
