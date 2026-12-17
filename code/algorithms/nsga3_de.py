"""
NSGA-III with standard DE (DE/rand/1/bin), the closest baseline to the frozen core
(revision plan, points 4 and 11). Same framework as the core: shared initial
population, exact reference directions, N offspring per generation, bound clipping,
polynomial mutation and NSGA-III reference-direction survival. Only the variation
differs: DE/rand/1/bin with fixed F = 0.5 and CR = 0.9, no SBX, no adaptation.
normaliser = "pymoo" (original) or "scalefree" (utils/scalefree_norm.py).
"""
import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.core.initialization import Initialization
from pymoo.operators.sampling.lhs import LHS
from pymoo.algorithms.moo.nsga3 import ReferenceDirectionSurvival
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.display.multi import MultiObjectiveOutput
from algorithms.koa2 import polynomial_mutation


class NSGA3DE(Algorithm):

    def __init__(self, ref_dirs, pop_size=None, sampling=None, F=0.5, CR=0.9,
                 eta_m=20.0, normaliser="pymoo", output=MultiObjectiveOutput(), **kwargs):
        super().__init__(output=output, **kwargs)
        self.ref_dirs = np.asarray(ref_dirs)
        self.pop_size = len(self.ref_dirs) if pop_size is None else pop_size
        self.initialization = Initialization(LHS() if sampling is None else sampling)
        self.F, self.CR, self.eta_m = F, CR, eta_m
        assert normaliser in ("pymoo", "scalefree")
        self.normaliser = normaliser

    def _setup(self, problem, **kwargs):
        self.rng = np.random.default_rng(self.seed)
        self.survival = ReferenceDirectionSurvival(self.ref_dirs)
        if self.normaliser == "scalefree":
            from utils.scalefree_norm import attach_scalefree
            attach_scalefree(self.survival)

    def _initialize_infill(self):
        return self.initialization.do(self.problem, self.pop_size, algorithm=self,
                                      random_state=self.rng)

    def _initialize_advance(self, infills=None, **kwargs):
        self.pop = self.survival.do(self.problem, infills, n_survive=len(infills),
                                    random_state=self.rng)

    def _infill(self):
        rng, N = self.rng, self.pop_size
        X = self.pop.get("X")
        xl, xu = self.problem.xl, self.problem.xu
        idx = np.array([rng.choice(np.delete(np.arange(N), i), 3, replace=False) for i in range(N)])
        V = np.clip(X[idx[:, 0]] + self.F * (X[idx[:, 1]] - X[idx[:, 2]]), xl, xu)
        mask = rng.random(X.shape) < self.CR
        mask[np.arange(N), rng.integers(0, X.shape[1], N)] = True
        Xoff = polynomial_mutation(np.where(mask, V, X), xl, xu, rng, eta=self.eta_m)
        return Population.new(X=Xoff)

    def _advance(self, infills=None, **kwargs):
        merged = Population.merge(self.pop, infills)
        self.pop = self.survival.do(self.problem, merged, n_survive=self.pop_size,
                                    random_state=self.rng)

    def _set_optimum(self, **kwargs):
        F = self.pop.get("F")
        self.opt = self.pop[NonDominatedSorting().do(F, only_non_dominated_front=True)]
