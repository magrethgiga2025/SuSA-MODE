"""Metrics for the feature-selection study: 2-D HV, knee point, matched-size subsets and
Nogueira et al.'s (2018, JMLR) stability estimator."""
import numpy as np


def hv2d(F, ref=(1.1, 1.1)):
    F = np.asarray(F, float)
    F = F[np.all(F < ref, 1)]
    if not len(F):
        return 0.0
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    hv, best = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < best:
            hv += (ref[0] - f1) * (best - f2); best = f2
    return hv


def nd2(F):
    F = np.asarray(F); keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if (np.all(F <= F[i], 1) & np.any(F < F[i], 1)).any():
            keep[i] = False
    return keep


def knee_index(F):
    """Front point farthest from the line joining the two ends of the normalised front."""
    F = np.asarray(F, float)
    if len(F) <= 2:
        return int(np.argmin(F[:, 1]))
    lo, hi = F.min(0), F.max(0)
    G = (F - lo) / np.where(hi > lo, hi - lo, 1.0)
    a, b = G[np.argmin(G[:, 0])], G[np.argmax(G[:, 0])]
    u, v = b - a, G - a
    d = np.abs(u[0] * v[:, 1] - u[1] * v[:, 0]) / max(np.linalg.norm(u), 1e-12)
    return int(np.argmax(d))


def matched_subset(masks, F, k):
    """The front subset whose size is closest to k (ties: lower training error)."""
    sizes = masks.sum(1)
    order = np.lexsort((F[:, 1], np.abs(sizes - k)))
    return masks[order[0]]


def nogueira(Z):
    """Stability of M subsets (rows of a boolean M x d matrix); 1 = identical subsets."""
    Z = np.asarray(Z, float); M, d = Z.shape
    p = Z.mean(0); k = Z.sum(1).mean()
    s2 = M / (M - 1) * p * (1 - p)
    denom = (k / d) * (1 - k / d)
    return float(1 - s2.mean() / denom) if denom > 0 else 1.0


def nogueira_ci(Z, alpha=0.05):
    """Asymptotic confidence interval of Nogueira et al. (2018), Theorem 1."""
    Z = np.asarray(Z, float); M, d = Z.shape
    phi = nogueira(Z)
    p = Z.mean(0); k = Z.sum(1).mean(); kbar = k
    denom = (kbar / d) * (1 - kbar / d)
    if denom <= 0:
        return phi, phi, phi
    phis = np.empty(M)
    for i in range(M):                       # per-run influence terms
        ki = Z[i].sum()
        phis[i] = (1 / denom) * ((Z[i] * p).mean() - ki * kbar / d ** 2
                                 + (phi / 2) * ((2 * kbar * ki) / d ** 2 - ki / d - kbar / d + 1))
    var = 4 / M ** 2 * np.sum((phis - phis.mean()) ** 2)
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2)
    return phi, phi - z * np.sqrt(var), phi + z * np.sqrt(var)
