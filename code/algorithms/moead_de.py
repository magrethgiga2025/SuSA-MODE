"""
MOEA/D-DE and MOEA/D-FRRMAB, written from the original papers (revision point 11 baselines).

  MOEA/D-DE      H. Li and Q. Zhang, IEEE TEVC 13(2):284-302, 2009.
                 T = 20 neighbours, delta = 0.9 (mating from the neighbourhood), nr = 2 (maximal
                 replacements), DE/rand/1 with F = 0.5 and CR = 1.0, polynomial mutation (eta = 20,
                 p_m = 1/n), out-of-bound values clipped to the bounds (the rule every algorithm in
                 this study uses; the paper resets them at random), Tchebycheff
                 aggregation with the ideal point. Every subproblem produces one child per generation.
  MOEA/D-FRRMAB  K. Li, A. Fialho, S. Kwong and Q. Zhang, IEEE TEVC 18(1):114-130, 2014.
                 Same framework, plus: a pool of four DE strategies (rand/1, rand/2, current-to-rand/2,
                 current-to-rand/1), chosen by a bandit on the fitness-rate-rank (sliding window
                 W = 0.5 N, scaling C = 5, decay D = 1); subproblem selection by utility (the m
                 boundary subproblems plus 10-tournament selection up to N/5 per generation; utilities
                 updated every 50 generations).

Both are steady-state: the shared initial population is evaluated once (N evaluations) and every
child costs one evaluation, so the budget is counted exactly as for every other algorithm
(max_evals includes the initial population). The weight vectors are the same exact reference
directions as NSGA-III / SuSA-MODE (factory._exact_ref_dirs). The final population is returned;
the runner keeps its non-dominated subset, the convention used for every algorithm.
"""
import numpy as np


def _evaluate(problem, X):
    out = problem.evaluate(np.atleast_2d(X), return_values_of=["F"])
    if isinstance(out, dict):
        out = out["F"]
    if isinstance(out, (tuple, list)):
        out = out[0]
    return np.asarray(out, float)


def _tch(F, w, z):
    """Tchebycheff value of each row of F for weight w (zero weights -> 1e-6, as is common)."""
    return np.max(np.maximum(w, 1e-6) * np.abs(F - z), axis=-1)


def _pm(y, xl, xu, rng, eta=20.0):
    n = len(y); pm = 1.0 / n
    y = y.copy()
    for k in np.flatnonzero(rng.random(n) < pm):
        lo, hi = xl[k], xu[k]
        span = hi - lo
        if span <= 0:
            continue
        d1, d2 = (y[k] - lo) / span, (hi - y[k]) / span
        r = rng.random(); mut_pow = 1.0 / (eta + 1.0)
        if r < 0.5:
            xy = 1.0 - d1
            val = 2.0 * r + (1.0 - 2.0 * r) * xy ** (eta + 1.0)
            dq = val ** mut_pow - 1.0
        else:
            xy = 1.0 - d2
            val = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * xy ** (eta + 1.0)
            dq = 1.0 - val ** mut_pow
        y[k] = min(max(y[k] + dq * span, lo), hi)
    return y


def _reset(y, xl, xu, rng, mode="clip"):
    """Bound handling. "clip" (default) is the rule used by every algorithm in this study and by
    PlatEMO; "random" is the reset of the original MOEA/D-DE paper (kept for the DTLZ6 check)."""
    if mode == "clip":
        return np.clip(y, xl, xu)
    bad = (y < xl) | (y > xu)
    if bad.any():
        y = y.copy(); y[bad] = xl[bad] + rng.random(bad.sum()) * (xu[bad] - xl[bad])
    return y


class _MOEADBase:
    T, delta, nr, F, CR = 20, 0.9, 2, 0.5, 1.0

    def __init__(self, ref_dirs, seed=0):
        self.W = np.asarray(ref_dirs, float)
        self.N = len(self.W)
        self.rng = np.random.default_rng(seed)
        d = np.linalg.norm(self.W[:, None] - self.W[None], axis=2)
        self.B = np.argsort(d, axis=1)[:, :min(self.T, self.N)]

    def _pool(self, i):
        return self.B[i] if self.rng.random() < self.delta else np.arange(self.N)

    def _replace(self, y, fy, P):
        """Replace up to nr solutions of P whose Tchebycheff value fy improves.
        Returns the sum of the relative improvements (fitness improvement rate)."""
        self.z = np.minimum(self.z, fy)
        fir, c = 0.0, 0
        for j in self.rng.permutation(P):
            if c >= self.nr:
                break
            old = _tch(self.Fp[j], self.W[j], self.z); new = _tch(fy, self.W[j], self.z)
            if new <= old:
                if old > 0:
                    fir += (old - new) / old
                self.X[j], self.Fp[j] = y, fy
                c += 1
        return fir

    def run(self, problem, X0, max_evals, trace=None, trace_every=None):
        xl, xu = np.asarray(problem.xl, float), np.asarray(problem.xu, float)
        self.X = np.asarray(X0, float)[:self.N].copy()
        self.Fp = _evaluate(problem, self.X)
        self.z = self.Fp.min(axis=0)
        self.n_eval = len(self.X)
        self._next_trace = trace_every or np.inf
        self._setup()
        while self.n_eval < max_evals:
            for i in self._select():
                if self.n_eval >= max_evals:
                    break
                P = self._pool(i)
                y, op = self._child(i, P, xl, xu)
                y = _pm(_reset(y, xl, xu, self.rng), xl, xu, self.rng)
                fy = _evaluate(problem, y[None])[0]
                self.n_eval += 1
                fir = self._replace(y, fy, P)
                self._credit(op, fir)
                if trace is not None and self.n_eval >= self._next_trace:
                    trace(self.n_eval, self.Fp)
                    self._next_trace += trace_every
            self._end_generation()
        return self.X, self.Fp

    # defaults: MOEA/D-DE
    def _setup(self):
        pass

    def _select(self):
        return self.rng.permutation(self.N)

    def _child(self, i, P, xl, xu):
        r1, r2 = self.rng.choice(P, 2, replace=False) if len(P) >= 2 else self.rng.choice(self.N, 2, replace=False)
        v = self.X[i] + self.F * (self.X[r1] - self.X[r2])
        mask = self.rng.random(len(v)) < self.CR
        mask[self.rng.integers(len(v))] = True
        return np.where(mask, v, self.X[i]), None

    def _credit(self, op, fir):
        pass

    def _end_generation(self):
        pass


class MOEADDE(_MOEADBase):
    """MOEA/D-DE (Li and Zhang 2009)."""


class MOEADFRRMAB(_MOEADBase):
    """MOEA/D-FRRMAB (Li, Fialho, Kwong and Zhang 2014)."""
    C, D, n_ops, utility_period = 5.0, 1.0, 4, 50

    def _setup(self):
        self.Wwin = max(1, int(0.5 * self.N))
        self.window = []                                  # (op, FIR) pairs, most recent last
        self.pi = np.ones(self.N)
        self.old_tch = np.array([_tch(self.Fp[i], self.W[i], self.z) for i in range(self.N)])
        self.gen = 0
        M = self.W.shape[1]
        self.boundary = np.array([int(np.argmax(self.W[:, m])) for m in range(M)])

    def _select(self):
        n_sel = max(1, self.N // 5)
        I = list(dict.fromkeys(self.boundary.tolist()))
        while len(I) < n_sel:
            cand = self.rng.choice(self.N, min(10, self.N), replace=False)
            I.append(int(cand[np.argmax(self.pi[cand])]))
        return np.array(I)

    def _frr(self):
        reward = np.zeros(self.n_ops); count = np.zeros(self.n_ops)
        for op, fir in self.window:
            reward[op] += fir; count[op] += 1
        rank = np.empty(self.n_ops, int)
        rank[np.argsort(-reward, kind="stable")] = np.arange(1, self.n_ops + 1)
        decay = self.D ** rank * reward
        frr = decay / decay.sum() if decay.sum() > 0 else np.zeros(self.n_ops)
        return frr, count

    def _choose_op(self):
        frr, count = self._frr()
        unused = np.flatnonzero(count == 0)
        if len(unused):
            return int(self.rng.choice(unused))
        return int(np.argmax(frr + self.C * np.sqrt(2.0 * np.log(count.sum()) / count)))

    def _child(self, i, P, xl, xu):
        op = self._choose_op()
        P = P if len(P) >= 5 else np.arange(self.N)
        r = self.rng.choice(P, 5, replace=False)
        X, F = self.X, self.F
        xi = X[i]
        if op == 0:                                       # DE/rand/1
            v = xi + F * (X[r[0]] - X[r[1]])
        elif op == 1:                                     # DE/rand/2
            v = xi + F * (X[r[0]] - X[r[1]]) + F * (X[r[2]] - X[r[3]])
        elif op == 2:                                     # DE/current-to-rand/2
            K = self.rng.random()
            v = xi + K * (xi - X[r[0]]) + F * (X[r[1]] - X[r[2]]) + F * (X[r[3]] - X[r[4]])
        else:                                             # DE/current-to-rand/1
            K = self.rng.random()
            v = xi + K * (xi - X[r[0]]) + F * (X[r[1]] - X[r[2]])
        if op in (0, 1):                                  # binomial crossover for the rand/* strategies
            mask = self.rng.random(len(v)) < self.CR
            mask[self.rng.integers(len(v))] = True
            v = np.where(mask, v, xi)
        return v, op

    def _credit(self, op, fir):
        self.window.append((op, fir))
        if len(self.window) > self.Wwin:
            self.window.pop(0)

    def _end_generation(self):
        self.gen += 1
        if self.gen % self.utility_period == 0:
            new = np.array([_tch(self.Fp[i], self.W[i], self.z) for i in range(self.N)])
            with np.errstate(divide="ignore", invalid="ignore"):
                delta = np.where(self.old_tch > 0, (self.old_tch - new) / self.old_tch, 0.0)
            self.pi = np.where(delta > 0.001, 1.0, (0.95 + 0.05 * delta / 0.001) * self.pi)
            self.old_tch = new


ALGS = {"MOEA/D-DE": MOEADDE, "MOEA/D-FRRMAB": MOEADFRRMAB}


def run_standalone(name, problem, ref_dirs, X0, max_evals, seed, trace=None, trace_every=None):
    alg = ALGS[name](ref_dirs, seed=seed)
    X, F = alg.run(problem, X0, max_evals, trace=trace, trace_every=trace_every)
    return X, F, alg.n_eval
