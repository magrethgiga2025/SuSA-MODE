import inspect, numpy as np
from config import build_problem, PROBLEMS, POP_SIZE, N_ARCHIVE
from algorithms.factory import build_algorithm
from utils.common_init import shared_initial_population
from utils.scalefree_norm import ScaleFreeHyperplaneNormalization as SF
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import algorithms.koa2 as K

name, M, kind, kw = [p for p in PROBLEMS if p[0] == "DTLZ2"][0]
p = build_problem(kind, kw); X = shared_initial_population(p, POP_SIZE, 1)
F = p.evaluate(X, return_values_of=["F"]); a = 2.0 ** np.array([0, 10, -7])
nds = NonDominatedSorting().do(F, only_non_dominated_front=True)
A, B = SF(3), SF(3); A.update(F, nds=nds); B.update(F * a, nds=nds)
print("1 direct SF update invariant:", np.array_equal(A.extreme_points, B.extreme_points / a),
      np.array_equal(A.nadir_point, B.nadir_point / a))
alg = build_algorithm("KOA-II-PopGuide-SF", n_obj=3, pop_size=POP_SIZE, n_archive=N_ARCHIVE, seed=1, init_X=X)
print("2 normaliser attribute:", getattr(alg, "normaliser", "MISSING"))
alg.setup(p, termination=("n_gen", 3), seed=1, verbose=False)
print("3 norm class after setup:", type(alg.survival.norm).__name__)
alg.next()
print("4 norm class after gen 0:", type(alg.survival.norm).__name__)
print("5 koa2 file:", K.__file__, "| has 'scalefree':", "scalefree" in inspect.getsource(K))
import pymoo.algorithms.moo.nsga3 as N
src = inspect.getsource(N.ReferenceDirectionSurvival._do)
print("6 _do uses self.norm:", "self.norm" in src)
