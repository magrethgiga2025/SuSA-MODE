"""
Scale-free NSGA-III normalisation (revision plan, point 4).

pymoo 0.6.1.6 (nsga3.py) finds the extreme points with an achievement scalarising
function on RAW objective values f_j - z*_j, sets values below the absolute constant
1e-3 to zero, rejects hyperplane intercepts below the absolute constant 1e-6 and
treats ranges below 1e-6 as degenerate. All four steps depend on the units of the
objectives, so multiplying one objective by a constant can change the survivors.

ScaleFreeHyperplaneNormalization makes the same decisions on objectives divided by
their observed range r_j = f_j^max - z*_j (running worst point minus ideal point):
  * extreme points: ASF on (f_j - z*_j) / r_j; values below 1e-3 (in range units) -> 0,
  * hyperplane fitted in range units; intercepts rejected if below 1e-6 (range units),
  * a hyperplane with condition number above 1e10 counts as failed (pymoo keeps
    such planes, whose solution is then rounding noise),
  * a range counts as degenerate if (nadir_j - z*_j) / r_j <= 1e-6.
Everything else (ideal point, running worst point, fall-backs) is unchanged.
For positive scale factors a_j every decision is then the same as for the unscaled
problem; for a_j = 2^k the arithmetic is also exact, so whole runs are bit-identical
(tested by verify_scale_invariance.py).

Use:  survival = scalefree_survival(ref_dirs)   or   attach_scalefree(survival)
"""
import warnings
import numpy as np
from numpy.linalg import LinAlgError
from pymoo.algorithms.moo.nsga3 import ReferenceDirectionSurvival, HyperplaneNormalization

EPS_ZERO = 1e-3      # same constants as pymoo, now relative to the objective ranges
EPS_PLANE = 1e-6
COND_MAX = 1e10     # hyperplanes worse conditioned than this are treated as degenerate


def _ranges(ideal, worst):
    r = worst - ideal
    return np.where(np.isfinite(r) & (r > 0), r, 1.0)


def get_extreme_points_sf(F, ideal_point, ranges, extreme_points=None):
    weights = np.eye(F.shape[1])
    weights[weights == 0] = 1e6
    _F = F if extreme_points is None else np.concatenate([extreme_points, F], axis=0)
    __F = (_F - ideal_point) / ranges
    __F[__F < EPS_ZERO] = 0
    F_asf = np.max(__F * weights[:, None, :], axis=2)
    return _F[np.argmin(F_asf, axis=1), :]


def get_nadir_point_sf(extreme_points, ideal_point, worst_point, worst_of_front,
                       worst_of_population, ranges):
    # the hyperplane is fitted in range units, so its conditioning and the
    # acceptance checks do not depend on how the objectives are scaled
    try:
        M = (extreme_points - ideal_point) / ranges
        b = np.ones(extreme_points.shape[1])
        if np.linalg.cond(M) > COND_MAX:     # (near-)singular plane: its solution is
            raise LinAlgError()              # rounding noise, so use the fall-back
        plane = np.linalg.solve(M, b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            intercepts = 1 / plane
        if not np.allclose(np.dot(M, plane), b) or np.any(intercepts <= EPS_PLANE):
            raise LinAlgError()
        nadir_point = ideal_point + intercepts * ranges
        b = nadir_point > worst_point
        nadir_point[b] = worst_point[b]
    except LinAlgError:
        nadir_point = worst_of_front
    b = (nadir_point - ideal_point) / ranges <= EPS_PLANE
    nadir_point[b] = worst_of_population[b]
    return nadir_point


class ScaleFreeHyperplaneNormalization(HyperplaneNormalization):

    def update(self, F, nds=None):
        self.ideal_point = np.min(np.vstack((self.ideal_point, F)), axis=0)
        self.worst_point = np.max(np.vstack((self.worst_point, F)), axis=0)
        if nds is None:
            nds = np.arange(len(F))
        r = _ranges(self.ideal_point, self.worst_point)
        self.extreme_points = get_extreme_points_sf(F[nds, :], self.ideal_point, r,
                                                    extreme_points=self.extreme_points)
        self.nadir_point = get_nadir_point_sf(self.extreme_points, self.ideal_point,
                                              self.worst_point, np.max(F[nds, :], axis=0),
                                              np.max(F, axis=0), r)


def attach_scalefree(survival):
    survival.norm = ScaleFreeHyperplaneNormalization(survival.ref_dirs.shape[1])
    return survival


def scalefree_survival(ref_dirs):
    return attach_scalefree(ReferenceDirectionSurvival(ref_dirs))
