"""Objective rescaling wrapper for E4 (revision point 8): f -> (a_1 f_1, ..., a_M f_M)."""
import numpy as np
from pymoo.core.problem import Problem


class Scaled(Problem):
    def __init__(self, inner, a):
        super().__init__(n_var=inner.n_var, n_obj=inner.n_obj, xl=inner.xl, xu=inner.xu)
        self.inner, self.a = inner, np.asarray(a, float)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.inner.evaluate(x, return_values_of=["F"]) * self.a


def factors(kind, M):
    if kind == "none":
        return np.ones(M)
    if kind == "pow2":                   # exact in floating point
        return 2.0 ** np.array([0, 10, -7, 5, 3, -4, 8, -2, 6, -9][:M], float)
    if kind == "gen":                    # general factors, 6 orders of magnitude apart
        return np.array([1, 1e3, 1e-3, 1e2, 1e-2, 10, 0.1, 1e3, 1e-3, 1][:M], float)
    raise ValueError(kind)
