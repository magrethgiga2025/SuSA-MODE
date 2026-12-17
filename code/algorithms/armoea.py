"""
AR-MOEA (Tian, Cheng, Zhang, Cheng and Jin, IEEE TEVC 22(4):609-622, 2018), line-by-line port of the
PlatEMO implementation (Algorithms/Multi-objective optimization/AR-MOEA: ARMOEA.m, UpdateRefPoint.m,
CalDistance.m, EnvironmentalSelection.m, MatingSelection.m), unconstrained case.

Kept from PlatEMO
  * reference-point adaptation (UpdateRefPoint), the adaptive distance (CalDistance), the IGD-NS based
    fitness in mating selection and the iterative IGD-NS truncation of the last front (LastSelection);
  * binary tournament on that fitness; OperatorGA = SBX (p_c = 1, eta_c = 20, each variable crossed
    with probability 0.5) and polynomial mutation (p_m = 1/D, eta_m = 20), as in PlatEMO.
Changed for this study (the same for every algorithm)
  * initial reference points: the exact reference directions with N = 100 points used by every
    algorithm (PlatEMO's UniformPoint gives a different, problem-size dependent count);
  * initial population: the shared initial population of each seed;
  * budget: 30,000 evaluations including the initial population; out-of-bound values clipped.
MATLAB indexing is 1-based and column-major; the comments give the MATLAB line each block follows.
"""
import numpy as np


def _evaluate(problem, X):
    out = problem.evaluate(np.atleast_2d(X), return_values_of=["F"])
    if isinstance(out, dict):
        out = out["F"]
    if isinstance(out, (tuple, list)):
        out = out[0]
    return np.asarray(out, float)


def nd_sort(F):
    """Front number of every row (1 = non-dominated), like PlatEMO NDSort(F, inf)."""
    n = len(F); front = np.zeros(n, int); left = np.arange(n); k = 1
    while len(left):
        G = F[left]
        dom = np.all(G[:, None] <= G[None], 2) & np.any(G[:, None] < G[None], 2)
        nd = ~dom.any(0)
        front[left[nd]] = k; left = left[~nd]; k += 1
    return front


def nd_sort_n(F, N):
    """PlatEMO [FrontNo, MaxFNo] = NDSort(F, N): MaxFNo is the first front that reaches N solutions."""
    front = nd_sort(F)
    counts = np.cumsum(np.bincount(front)[1:])
    maxf = int(np.searchsorted(counts, N) + 1)
    return front, maxf


def _cos_sim(A, B):
    """1 - pdist2(A, B, 'cosine'); NaN for zero vectors (as MATLAB)."""
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = (A @ B.T) / (na[:, None] * nb[None])
    S[(na == 0)[:, None] | (nb == 0)[None]] = np.nan
    return S


def _nanmax_rows(S):
    with np.errstate(all="ignore"):
        out = np.where(np.all(np.isnan(S), axis=1), np.nan, np.nanmax(np.where(np.isnan(S), -np.inf, S), axis=1))
    return out


def _nanargmin(v):
    """MATLAB [~, x] = min(v): NaN ignored, first index on ties."""
    v = np.where(np.isnan(v), np.inf, v)
    return int(np.argmin(v))


def cal_distance(PopObj, RefPoint):
    """CalDistance.m: distance to reference points rescaled onto the population."""
    N, NR = len(PopObj), len(RefPoint)
    PopObj = np.maximum(PopObj, 1e-6); RefPoint = np.maximum(RefPoint, 1e-6)
    Cosine = np.clip(_cos_sim(PopObj, RefPoint), -1.0, 1.0)
    NormR = np.linalg.norm(RefPoint, axis=1)
    NormP = np.linalg.norm(PopObj, axis=1)
    d1 = NormP[:, None] * Cosine
    d2 = NormP[:, None] * np.sqrt(1.0 - Cosine ** 2)
    nearest = np.argmin(d2, axis=0)                                   # [~,nearest] = min(d2,[],1)
    scale = d1[nearest, np.arange(NR)] / NormR                        # d1(N.*(0:NR-1)+nearest)'./NormR
    R = RefPoint * scale[:, None]
    return np.linalg.norm(PopObj[:, None] - R[None], axis=2)          # pdist2(PopObj,RefPoint)


def update_ref_point(Archive, W, Range):
    """UpdateRefPoint.m. Archive: objective vectors. Returns Archive, RefPoint, Range."""
    if len(Archive):
        Archive = Archive[nd_sort(Archive) == 1]
        Archive = np.unique(Archive, axis=0)                          # unique(...,'rows')
    NA, NW = len(Archive), len(W)
    if Range is not None:
        if NA:
            Range = Range.copy(); Range[0] = np.min(np.vstack([Range[0][None], Archive]), axis=0)
    elif NA:
        Range = np.vstack([Archive.min(0), Archive.max(0)])
    if NA <= 1:
        return Archive, W.copy(), Range
    tArchive = Archive - Range[0]
    Ws = W * (Range[1] - Range[0])
    Distance = cal_distance(tArchive, Ws)
    nearestP = np.argmin(Distance, axis=0)
    ContributingS = np.unique(nearestP)
    nearestW = np.argmin(Distance, axis=1)
    ValidW = np.unique(nearestW[ContributingS])
    Choose = np.isin(np.arange(NA), ContributingS)
    Cosine = _cos_sim(tArchive, tArchive); np.fill_diagonal(Cosine, 0.0)
    while Choose.sum() < min(3 * NW, NA):
        unSelected = np.flatnonzero(~Choose)
        x = _nanargmin(_nanmax_rows(Cosine[np.ix_(~Choose, Choose)]))
        Choose[unSelected[x]] = True
    Archive, tArchive = Archive[Choose], tArchive[Choose]
    RefPoint = np.vstack([Ws[ValidW], tArchive])
    Choose = np.r_[np.ones(len(ValidW), bool), np.zeros(len(tArchive), bool)]
    Cosine = _cos_sim(RefPoint, RefPoint); np.fill_diagonal(Cosine, 0.0)
    while Choose.sum() < min(NW, len(RefPoint)):
        Selected = np.flatnonzero(~Choose)
        x = _nanargmin(_nanmax_rows(Cosine[np.ix_(~Choose, Choose)]))
        Choose[Selected[x]] = True
    return Archive, RefPoint[Choose], Range


def _igdns_fitness(PopObj, RefPoint, Range):
    """Shared part of MatingSelection.m and LastSelection: returns dis, rank, Convergence."""
    N = len(PopObj)
    Distance = cal_distance(PopObj - Range[0], RefPoint)
    Convergence = Distance.min(axis=1)
    rank = np.argsort(Distance, axis=0, kind="stable")                # [dis,rank] = sort(Distance,1)
    dis = np.take_along_axis(Distance, rank, axis=0)
    return dis, rank, Convergence


def _metric(dis, rank, Convergence, Remain):
    """Metric of LastSelection / fitness of MatingSelection for the solutions in Remain."""
    N = len(Remain)
    Noncontributing = Remain.copy(); Noncontributing[rank[0]] = False
    METRIC = dis[0].sum() + Convergence[Noncontributing].sum()
    Metric = np.full(N, np.inf)
    Metric[Noncontributing] = METRIC - Convergence[Noncontributing]
    for p in np.flatnonzero(Remain & ~Noncontributing):
        temp = rank[0] == p
        nc = np.zeros(N, bool); nc[rank[1, temp]] = True
        nc &= Noncontributing
        Metric[p] = METRIC - dis[0, temp].sum() + dis[1, temp].sum() - Convergence[nc].sum()
    return Metric


def last_selection(PopObj, RefPoint, Range, K):
    N, NR = len(PopObj), len(RefPoint)
    dis, rank, Convergence = _igdns_fitness(PopObj, RefPoint, Range)
    Remain = np.ones(N, bool)
    while Remain.sum() > K:
        Metric = _metric(dis, rank, Convergence, Remain)
        dele = int(np.argmin(Metric))
        keep = rank != dele                                            # each column holds dele once
        n = Remain.sum() - 1
        dis = dis.T[keep.T].reshape(NR, n).T                          # reshape(dis(temp),sum(Remain)-1,NR)
        rank = rank.T[keep.T].reshape(NR, n).T
        Remain[dele] = False
    return Remain


def environmental_selection(X, F, RefPoint, Range, N):
    front, maxf = nd_sort_n(F, N)
    Next = front < maxf
    Last = np.flatnonzero(front == maxf)
    choose = last_selection(F[Last], RefPoint, Range, N - Next.sum())
    Next[Last[choose]] = True
    X, F = X[Next], F[Next]
    Range = Range.copy()
    Range[1] = F.max(axis=0)
    Range[1, Range[1] - Range[0] < 1e-6] = 1.0
    return X, F, Range


def mating_selection(F, RefPoint, Range, rng):
    N = len(F)
    if N > 1:
        dis, rank, Convergence = _igdns_fitness(F, RefPoint, Range)
        fitness = _metric(dis, rank, Convergence, np.ones(N, bool))
    else:
        fitness = np.zeros(N)
    # TournamentSelection(2, N, CV, -Fitness) with CV = 0: lower -Fitness wins, ties -> lower index order
    key = -fitness
    order = np.lexsort((np.arange(N), key)); r = np.empty(N, int); r[order] = np.arange(N)
    P = rng.integers(0, N, size=(2, N))
    best = np.argmin(r[P], axis=0)
    return P[best, np.arange(N)]


def operator_ga(Parent, xl, xu, rng, proC=1.0, disC=20.0, proM=1.0, disM=20.0):
    """PlatEMO OperatorGA (real): SBX + polynomial mutation; N parents -> N offspring."""
    half = len(Parent) // 2
    P1, P2 = Parent[:half], Parent[half:2 * half]
    n, D = P1.shape
    mu = rng.random((n, D))
    beta = np.where(mu <= 0.5, (2 * mu) ** (1 / (disC + 1)), (2 - 2 * mu) ** (-1 / (disC + 1)))
    beta = beta * (-1.0) ** rng.integers(0, 2, (n, D))
    beta[rng.random((n, D)) < 0.5] = 1.0
    beta[np.repeat(rng.random((n, 1)) > proC, D, axis=1)] = 1.0
    O = np.vstack([(P1 + P2) / 2 + beta * (P1 - P2) / 2, (P1 + P2) / 2 - beta * (P1 - P2) / 2])
    Lo, Up = np.broadcast_to(xl, O.shape), np.broadcast_to(xu, O.shape)
    site = rng.random(O.shape) < proM / D
    mu = rng.random(O.shape)
    O = np.minimum(np.maximum(O, Lo), Up)
    span = np.where(Up - Lo > 0, Up - Lo, 1.0)
    t = site & (mu <= 0.5)
    O[t] = O[t] + (Up[t] - Lo[t]) * ((2 * mu[t] + (1 - 2 * mu[t]) * (1 - (O[t] - Lo[t]) / span[t]) ** (disM + 1)) ** (1 / (disM + 1)) - 1)
    t = site & (mu > 0.5)
    O[t] = O[t] + (Up[t] - Lo[t]) * (1 - (2 * (1 - mu[t]) + 2 * (mu[t] - 0.5) * (1 - (Up[t] - O[t]) / span[t]) ** (disM + 1)) ** (1 / (disM + 1)))
    return np.clip(O, xl, xu)


def run_armoea(problem, ref_dirs, X0, max_evals, seed, trace=None, trace_every=None):
    rng = np.random.default_rng(seed)
    xl, xu = np.asarray(problem.xl, float), np.asarray(problem.xu, float)
    W = np.asarray(ref_dirs, float); N = len(X0)
    X = np.asarray(X0, float).copy(); F = _evaluate(problem, X); n_eval = len(X)
    Archive, RefPoint, Range = update_ref_point(F.copy(), W, None)
    next_trace = trace_every or np.inf
    while n_eval < max_evals:
        pool = mating_selection(F, RefPoint, Range, rng)
        Xo = operator_ga(X[pool], xl, xu, rng)[: max_evals - n_eval]
        Fo = _evaluate(problem, Xo); n_eval += len(Xo)
        Archive, RefPoint, Range = update_ref_point(np.vstack([Archive, Fo]), W, Range)
        X, F, Range = environmental_selection(np.vstack([X, Xo]), np.vstack([F, Fo]), RefPoint, Range, N)
        if trace is not None and n_eval >= next_trace:
            trace(n_eval, F); next_trace += trace_every
    return X, F, n_eval
