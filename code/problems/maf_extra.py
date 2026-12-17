"""
MaF2 and MaF5 from the MaF many-objective benchmark suite (held-out problems,
revision point 3). NumPy port of the PlatEMO reference implementation:

    R. Cheng, M. Li, Y. Tian, X. Zhang, S. Yang, Y. Jin, X. Yao.
    "A benchmark test suite for evolutionary many-objective optimization."
    Complex & Intelligent Systems, 3(1):67-81, 2017.

MaF2 (DTLZ2BZ): concave front restricted to a band of each angle, with one
                distance function per objective.
MaF5 (badly scaled DTLZ4): concave front with strongly biased position
                variables (x^100) and objective scales 2^M, ..., 2^1.

Both Pareto fronts are attained at known optimal distance variables (x = 0.5),
so the reference set is computed by sampling the position variables densely,
evaluating the objectives with the optimal distance variables, and keeping the
non-dominated points. This avoids hand-deriving the restricted MaF2 front.
"""
import numpy as np
from pymoo.core.problem import Problem
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# ----------------------------------------------------------------------
# objective functions (pure NumPy, testable without pymoo)
# ----------------------------------------------------------------------
def maf2_objectives(X, M):
    N, D = X.shape
    seg = (D - M + 1) // M
    g = np.zeros((N, M))
    for m in range(M):                      # m = 0..M-1  (PlatEMO m = 1..M)
        lo = M - 1 + m * seg
        hi = M - 1 + (m + 1) * seg if m < M - 1 else D
        g[:, m] = np.sum(((X[:, lo:hi] / 2.0 + 0.25) - 0.5) ** 2, axis=1)
    theta = (X[:, :M - 1] / 2.0 + 0.25) * np.pi / 2.0
    ones = np.ones((N, 1))
    cos_part = np.fliplr(np.cumprod(np.hstack([ones, np.cos(theta)]), axis=1))
    sin_part = np.hstack([ones, np.sin(theta[:, ::-1])])
    return (1.0 + g) * cos_part * sin_part


def maf5_objectives(X, M, alpha=100.0):
    N, D = X.shape
    pos = X[:, :M - 1] ** alpha
    g = np.sum((X[:, M - 1:] - 0.5) ** 2, axis=1)
    theta = pos * np.pi / 2.0
    ones = np.ones((N, 1))
    cos_part = np.fliplr(np.cumprod(np.hstack([ones, np.cos(theta)]), axis=1))
    sin_part = np.hstack([ones, np.sin(theta[:, ::-1])])
    F = (1.0 + g)[:, None] * cos_part * sin_part
    return F * (2.0 ** np.arange(M, 0, -1))


def _sampled_front(obj, M, D, n_points=2000, n_samples=None, seed=12345, pos_transform=None):
    """Dense sample of the position variables with optimal distance variables,
    followed by non-dominated filtering and subsampling to n_points."""
    rng = np.random.default_rng(seed)
    n_samples = n_samples or max(20 * n_points, 40000)
    P = rng.random((n_samples, M - 1))
    if pos_transform is not None:
        P = pos_transform(P)
    X = np.hstack([P, np.full((n_samples, D - M + 1), 0.5)])
    F = obj(X, M)
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    F = F[nd]
    if len(F) > n_points:
        F = F[rng.choice(len(F), n_points, replace=False)]
    return F


class MaF2(Problem):
    def __init__(self, n_obj=3, n_var=None, **kwargs):
        n_var = n_obj + 9 if n_var is None else n_var
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=0,
                         xl=np.zeros(n_var), xu=np.ones(n_var), **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = maf2_objectives(X, self.n_obj)

    def pareto_front(self, n_points=2000, **kwargs):
        return _sampled_front(maf2_objectives, self.n_obj, self.n_var, n_points)


class MaF5(Problem):
    def __init__(self, n_obj=3, n_var=None, **kwargs):
        n_var = n_obj + 9 if n_var is None else n_var
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=0,
                         xl=np.zeros(n_var), xu=np.ones(n_var), **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = maf5_objectives(X, self.n_obj)

    def pareto_front(self, n_points=2000, **kwargs):
        # x^100 concentrates uniform samples at 0; sample the angles uniformly
        # instead (pos = u^(1/100)) so the whole front is covered.
        return _sampled_front(maf5_objectives, self.n_obj, self.n_var, n_points,
                              pos_transform=lambda P: P ** (1.0 / 100.0))
