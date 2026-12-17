"""
Archive-frequency guidance (AFFG), revision points 13 and 14.

Model (point 13). After each archive update, for every feature j
    q~_j = sum_{a in A} I(j in S_a) / |S_a|   /   sum_{a in A} 1 / |S_a|
    p_j  <- clip((1 - rho) p_j + rho q~_j, p_min, p_max),    e_j = p_j / mean(p)
with p_min = 1/(10 D), p_max = 1 - 1e-3, and the neutral start p_j = s_H / D (s_H = harmonic
mean of the initial archive's subset sizes). Every archived subset has the same total vote,
so q~ is a probability vector-valued model; with equal sizes it is the UMDA marginal.

Filter. p is updated once per generation (after the archive update) and the same p filters all
DE offspring of the next generation. After mutation and clipping, each DE offspring is compared
with its parent: a feature switched on is kept with probability min(1, max(e_j, a_min)), a
feature switched off with probability min(1, max(1/e_j, a_min)); a rejected flip restores the
parent's value. SBX offspring are not filtered.

Design alternatives for the pilot (point 14):
  mode   "filter" (above) | "pbil": each DE offspring's selection is resampled from Bernoulli(p)
  freq   "sc" size-corrected q~ (above) | "raw" share of subsets containing j |
         "band" raw shares computed within three subset-size bands and averaged
  source "archive" (the method) | "population" (control) | "shuffled" (control: archive
         frequencies assigned to a fixed random permutation of the features)
"""
import numpy as np


def decode_all(X):
    M = np.asarray(X) > 0.5
    empty = ~M.any(1)
    if empty.any():
        M[np.nonzero(empty)[0], np.argmax(np.asarray(X)[empty], axis=1)] = True
    return M


class AFFG:
    def __init__(self, D, rho=0.1, a_min=0.1, mode="filter", freq="sc", source="archive", seed=0):
        assert mode in ("filter", "pbil") and freq in ("sc", "raw", "band")
        assert source in ("archive", "population", "shuffled")
        self.D, self.rho, self.a_min = D, rho, a_min
        self.mode, self.freq, self.source = mode, freq, source
        self.p_min, self.p_max = 1.0 / (10 * D), 1.0 - 1e-3
        self.perm = np.random.default_rng(777_000 + seed).permutation(D)   # only for "shuffled"
        self.p = None
        self.trace = {"eff_n": [], "acc_on": [], "acc_off": []}

    def _frequency(self, M):
        sizes = M.sum(1).astype(float)
        if self.freq == "sc":
            w = 1.0 / sizes
            q = (M * w[:, None]).sum(0) / w.sum()
        elif self.freq == "raw":
            q = M.mean(0)
        else:
            edges = np.quantile(sizes, [1 / 3, 2 / 3])
            band = np.digitize(sizes, edges)
            q = np.mean([M[band == b].mean(0) for b in np.unique(band)], axis=0)
        if self.source == "shuffled":
            q = q[self.perm]
        return q

    def start(self, M):
        sH = len(M) / np.sum(1.0 / M.sum(1))
        self.p = np.full(self.D, sH / self.D)
        self._log_model()

    def update(self, M):
        q = self._frequency(M)
        self.p = np.clip((1 - self.rho) * self.p + self.rho * q, self.p_min, self.p_max)
        self._log_model()

    def _log_model(self):
        pi = self.p / self.p.sum()
        self.trace["eff_n"].append(float(np.exp(-np.sum(pi * np.log(pi)))))

    def apply(self, Xoff, Xpar, rng):
        """Filter (or resample) DE offspring Xoff against their parents Xpar."""
        Xoff = Xoff.copy()
        on_c, on_p = Xoff > 0.5, Xpar > 0.5
        if self.mode == "pbil":
            S = rng.random(Xoff.shape) < self.p[None, :]
            keep = S == on_c                                   # value already on the right side
            Xoff = np.where(keep, Xoff, np.where(S, 0.75, 0.25))
            self.trace["acc_on"].append(np.nan); self.trace["acc_off"].append(np.nan)
            return Xoff
        e = self.p / self.p.mean()
        flip_on, flip_off = on_c & ~on_p, ~on_c & on_p
        u = rng.random(Xoff.shape)
        acc_on = u < np.minimum(1.0, np.maximum(e, self.a_min))[None, :]
        acc_off = u < np.minimum(1.0, np.maximum(1.0 / e, self.a_min))[None, :]
        reject = (flip_on & ~acc_on) | (flip_off & ~acc_off)
        Xoff[reject] = Xpar[reject]
        self.trace["acc_on"].append(float((flip_on & acc_on).sum() / max(flip_on.sum(), 1)))
        self.trace["acc_off"].append(float((flip_off & acc_off).sum() / max(flip_off.sum(), 1)))
        return Xoff
