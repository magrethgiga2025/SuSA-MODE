"""
Three recent MOEAs added to E5 by addendum 2, ported line by line from the PlatEMO sources
(Algorithms/Multi-objective optimization/<name>/*.m), unconstrained case.

  PREA       J. Yuan, H.-L. Liu, F. Gu, Q. Zhang and Z. He, IEEE TEVC 25(1):75-86, 2021
             (PREA.m, MatingStrategy.m, PREA_Update.m; OperatorGAhalf)
  LMPFE      Y. Tian, L. Si, X. Zhang, K. C. Tan and Y. Jin, IEEE TSMC: Systems 53(1):623-634, 2023
             (LMPFE.m, adaptiveDivision.m, Allocation.m, subGFM.m, subFitness.m,
             EnvironmentalSelection.m, UpdateTheta.m; fPFE = 0.1, K = 5)
  RVEA-iGNG  Q. Liu, Y. Jin, M. Heiderich, T. Rodemann and G. Yu, IEEE TCYB 52(5):2698-2711, 2022
             (RVEAiGNG.m, InitilizeGrowingGasNet.m, TrainGrowingGasNet.m, EnvironmentalSelection.m,
             UpdateArchive.m; alpha = 2 and the network parameters of RVEAiGNG.m)

Common to every E5 algorithm: shared initial population, the N = 100 exact reference directions where
an algorithm needs reference vectors, clipping at the bounds, 30,000 evaluations including the initial
population. Where MATLAB would divide by zero or meet an empty set and produce NaN, the port uses a
safe value; each such place is marked "guard". A behaviour of the PlatEMO code that looks unintended
is kept as written and marked "as in PlatEMO".
"""
import numpy as np
from algorithms.armoea import _evaluate, nd_sort, nd_sort_n, operator_ga, _cos_sim


def _pdist(A, B):
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)


def _safe_range(lo, hi):
    r = hi - lo
    return np.where(r > 0, r, 1.0)                                    # guard: zero range


def _tournament(rng, n, *keys):
    """PlatEMO TournamentSelection(2, n, keys...): lexicographic sortrows rank, lower wins."""
    L = len(keys[0])
    order = np.lexsort(tuple(np.asarray(k, float) for k in reversed(keys)))
    rank = np.empty(L, int); rank[order] = np.arange(L)
    P = rng.integers(0, L, size=(2, n))
    return P[np.argmin(rank[P], axis=0), np.arange(n)]


# =============================================================================== PREA
def _prea_imatrix(PopObj):
    """IMatrix(i,j): max_k F_jk/F_ik - 1, or -(max_k F_ik/F_jk - 1) when the first is <= 0; diag Inf."""
    R = PopObj[None, :, :] / PopObj[:, None, :]                      # R[i,j,k] = F_jk / F_ik
    A = R.max(axis=2) - 1.0
    B = (1.0 / R).max(axis=2) - 1.0
    I = np.where(A <= 0, -B, A)
    np.fill_diagonal(I, np.inf)
    return I


def _prea_mating(I, rng, Ps=0.7):
    Num = len(I)
    Spouse = np.argmin(I, axis=1)
    change = np.flatnonzero(rng.random(Num) > Ps)
    Spouse[change] = rng.integers(0, Num, len(change))
    return np.r_[np.arange(Num), Spouse]


def _prea_update(X, F, N, Zmin):
    Num, M = F.shape
    PopObj = F - Zmin + 1e-6
    I = _prea_imatrix(PopObj)
    IrFit = I.min(axis=1)
    L1 = np.flatnonzero(IrFit >= 0)
    if len(L1) <= N:
        idx = np.argsort(-IrFit, kind="stable")[:N]
        return X[idx], F[idx], I[np.ix_(idx, idx)]
    X, F, PopObj, I = X[L1], F[L1], PopObj[L1], I[np.ix_(L1, L1)]
    Mid = I.copy(); n1 = len(L1)
    Values, Neigh = Mid.min(axis=1), Mid.argmin(axis=1)
    deleted = []
    for _ in range(n1 - N):
        d = int(np.argmin(Values)); deleted.append(d)
        Mid[d, :] = np.inf; Mid[:, d] = np.inf
        upd = np.flatnonzero(Neigh == d)
        if len(upd):
            Values[upd] = Mid[upd].min(axis=1); Neigh[upd] = Mid[upd].argmin(axis=1)
        Values[d] = np.inf
    best = np.setdiff1d(np.arange(n1), deleted)
    Zmax = PopObj[best].max(axis=0)
    out = np.flatnonzero((Zmax - PopObj).min(axis=1) < 0)
    keep = np.setdiff1d(np.arange(n1), out)
    X, F, PopObj, I = X[keep], F[keep], PopObj[keep], I[np.ix_(keep, keep)]
    Num = len(X)
    PopObj = PopObj / Zmax
    IrV, IrN = I.min(axis=1), I.argmin(axis=1)
    D = np.empty((Num, Num))
    for i in range(Num):
        Fd = PopObj - PopObj[i]
        D[i] = np.sqrt(np.maximum((Fd ** 2).sum(1) - Fd.sum(1) ** 2 / M, 0.0))
        D[i, i] = np.inf
    DisV, DisN = D.min(axis=1), D.argmin(axis=1)
    deleted = []
    for _ in range(Num - N):
        a = int(np.argmin(DisV)); b = int(DisN[a])
        k = a if IrV[a] < IrV[b] else b
        deleted.append(k)
        D[k, :] = np.inf; D[:, k] = np.inf
        upd = np.flatnonzero(DisN == k)
        if len(upd):
            DisV[upd] = D[upd].min(axis=1); DisN[upd] = D[upd].argmin(axis=1)
        DisV[deleted] = np.inf
        I[k, :] = np.inf; I[:, k] = np.inf
        upd = np.flatnonzero(IrN == k)
        if len(upd):
            IrV[upd] = I[upd].min(axis=1); IrN[upd] = I[upd].argmin(axis=1)
    keep = np.setdiff1d(np.arange(Num), deleted)
    return X[keep], F[keep], I[np.ix_(keep, keep)]


def run_prea(problem, ref_dirs, X0, max_evals, seed, trace=None, trace_every=None):
    rng = np.random.default_rng(seed)
    xl, xu = np.asarray(problem.xl, float), np.asarray(problem.xu, float)
    X = np.asarray(X0, float).copy(); F = _evaluate(problem, X); N = len(X); n_eval = N
    Zmin = F.min(axis=0)
    I = _prea_imatrix(F - Zmin + 1e-6)
    nxt = trace_every or np.inf
    while n_eval < max_evals:
        pool = _prea_mating(I, rng)
        Xo = operator_ga(X[pool], xl, xu, rng)[:len(pool) // 2]       # OperatorGAhalf
        Xo = Xo[: max_evals - n_eval]
        Fo = _evaluate(problem, Xo); n_eval += len(Xo)
        Zmin = np.minimum(Zmin, Fo.min(axis=0))
        X, F, I = _prea_update(np.vstack([X, Xo]), np.vstack([F, Fo]), N, Zmin)
        if trace is not None and n_eval >= nxt:
            trace(n_eval, F); nxt += trace_every
    return X, F, n_eval


# =============================================================================== LMPFE
def _lm_allocation(Obj, kPoint, R):
    """Allocation.m. As in PlatEMO, the radius test only looks at already assigned points, so every
    point ends up with its nearest centre."""
    K = len(R)
    if K == 1:
        return np.zeros(len(Obj), int)
    return np.argmin(_pdist(Obj, kPoint), axis=1)


def _lm_adaptive_division(PopObj, K, rng):
    N, M = PopObj.shape
    if K == 1:
        return np.zeros((1, M)), np.array([np.inf])
    fmin, fmax = PopObj.min(0), PopObj.max(0)
    P = (PopObj - fmin) / _safe_range(fmin, fmax)
    Dist = _pdist(P, P); np.fill_diagonal(Dist, np.inf)
    radius = Dist.min(axis=0).max()
    T = np.zeros(N, int); region = 1
    while (T == 0).any():
        seeds = np.array([int(np.flatnonzero(T == 0)[0])]); T[seeds] = region
        while True:
            Remain = np.flatnonzero(T == 0)
            nb = (Dist[np.ix_(seeds, Remain)] <= radius).sum(axis=0) if len(Remain) else np.zeros(0)
            seeds = Remain[nb >= 1]; T[seeds] = region
            if nb.sum() == 0:
                break
        region += 1
    True_ = len(np.unique(T))
    Center = np.zeros((True_, M)); R = np.ones(True_)
    for i in range(1, True_ + 1):
        cur = T == i
        Center[i - 1] = P[cur].mean(0)
        R[i - 1] = _pdist(P[cur], Center[i - 1][None]).max()
    sub = np.array([[i, (T == i).sum()] for i in range(1, True_ + 1)], float)   # tabulate
    if True_ > K:
        while (sub[:, 1] != np.inf).sum() > K:
            Ii = int(np.argmin(sub[:, 1]))
            Center[Ii] = np.inf; sub[Ii, 1] = np.inf; R[Ii] = -np.inf
            cur = np.flatnonzero(T == Ii + 1)
            with np.errstate(invalid="ignore"):
                dd = _pdist(P[cur], Center)
            dd[np.isnan(dd)] = np.inf
            T[cur] = np.argmin(dd, axis=1) + 1
            for k in np.flatnonzero(sub[:, 1] != np.inf):
                m = T == k + 1
                if m.any():
                    Center[k] = P[m].mean(0)
                    R[k] = _pdist(P[m], Center[k][None]).max() / np.sqrt(max(M - 1, 1))
    elif True_ < K:
        while (sub[:, 1] != -np.inf).sum() < K:
            Ii = int(np.argmax(sub[:, 1]))
            Center[Ii] = -np.inf; sub[Ii, 1] = -np.inf; R[Ii] = -np.inf
            cur = np.flatnonzero(T == Ii + 1)
            T1 = int(np.argmax(_pdist(P[cur], P[cur[rng.integers(len(cur))]][None])[:, 0]))
            T2 = int(np.argmax(_pdist(P[cur], P[cur[T1]][None])[:, 0]))
            Tt = np.argmin(_pdist(P[cur], P[cur[[T1, T2]]]), axis=1) + 1
            E = len(sub)
            T[cur] = Tt + E
            Center = np.vstack([Center, np.zeros((2, M))]); R = np.r_[R, 0.0, 0.0]
            for j in (1, 2):
                m = T == E + j
                Center[E + j - 1] = P[m].mean(0) if m.any() else P[cur].mean(0)    # guard: empty half
            R[E] = R[E + 1] = 0.5 * np.linalg.norm(Center[E] - Center[E + 1])
            sub = np.vstack([sub, [E + 1, (Tt == 1).sum()], [E + 2, (Tt == 2).sum()]])
    sel = np.abs(sub[:, 1]) != np.inf
    return Center[sel], R[sel]


def _lm_gfm(X):
    N, M = X.shape
    X = np.maximum(X, 1e-12)
    P = np.ones(M); lam = 1.0
    E = (X ** P).sum(1) - 1; MSE = np.mean(E ** 2)
    lX = np.log(X)
    for _ in range(1000):
        J = X ** P * lX
        while True:
            Delta = -np.linalg.solve(J.T @ J + lam * np.eye(M), J.T @ E)
            newP = P + Delta
            newE = (X ** newP).sum(1) - 1; newMSE = np.mean(newE ** 2)
            if newMSE < MSE and np.all(newP > 1e-3):
                P, E, MSE = newP, newE, newMSE; lam /= 1.08
                break
            elif lam > 1e8:
                return P
            else:
                lam *= 1.08
    return P


def _lm_subgfm(PopObj, Center, R, FrontNo):
    K = len(Center); N, M = PopObj.shape
    fmin, fmax = PopObj.min(0), PopObj.max(0)
    Obj = (PopObj - fmin) / _safe_range(fmin, fmax)
    if K == 1:
        return _lm_gfm(Obj[FrontNo == 1])[None]
    P = np.ones((K, M))
    tr = _lm_allocation(Obj, Center, R)
    first = np.zeros(N, bool)
    for i in range(K):
        cur = np.flatnonzero(tr == i)
        if len(cur):
            FNo, MFNo = nd_sort_n(PopObj[cur], len(cur))
            first[cur[(FNo < MFNo) | (FNo == 1)]] = True
    FT = tr[first]; RemainObj = Obj[first]
    if first.sum() > M:
        for i in range(K):
            cur = np.flatnonzero(FT == i)
            if len(cur):
                if len(cur) < M + 1:
                    cur = np.argsort(_pdist(RemainObj, Center[i][None])[:, 0], kind="stable")[:M + 1]
                P[i] = _lm_gfm(Obj[cur])                               # as in PlatEMO: Obj, not RemainObj
    return P


def _lm_interpoint(Obj, P):
    N = len(Obj)
    P = np.broadcast_to(P, Obj.shape)
    r = np.ones(N); lam = np.full(N, 0.002)
    with np.errstate(all="ignore"):
        E = ((r[:, None] * Obj) ** P).sum(1) - 1
        for _ in range(1000):
            newr = r - lam * E * (P * Obj ** P * r[:, None] ** (P - 1)).sum(1)
            newE = ((newr[:, None] * Obj) ** P).sum(1) - 1
            upd = (newr > 0) & (np.sum(newE ** 2) < np.sum(E ** 2))
            r[upd] = newr[upd]; E[upd] = newE[upd]
            lam[upd] *= 1.002; lam[~upd] /= 1.002
    return Obj * r[:, None]


def _lm_subfitness(PopObj, P, Center, R):
    K = len(R); N, M = PopObj.shape
    fmin, fmax = PopObj.min(0), PopObj.max(0)
    Obj = (PopObj - fmin) / _safe_range(fmin, fmax)
    if K == 1:
        IP = _lm_interpoint(Obj, P[0])
    else:
        IP = np.ones((N, M))
        tr = _lm_allocation(Obj, Center, R)
        for i in range(K):
            cur = np.flatnonzero(tr == i)
            if len(cur):
                IP[cur] = _lm_interpoint(Obj[cur], P[i])
    App = (IP - Obj).min(axis=1)
    Dis = np.abs(IP[:, None, :] - IP[None, :, :]).max(axis=2)        # distMax (Chebyshev)
    np.fill_diagonal(Dis, np.inf)
    return App, Dis


def _lm_env(X, F, P, theta, N, Center, R):
    FrontNo, MaxF = nd_sort_n(F, N)
    Next = np.flatnonzero(FrontNo <= MaxF)
    App, Dis = _lm_subfitness(F[Next], P, Center, R)
    PopObj, Fn = F[Next], FrontNo[Next]
    M = PopObj.shape[1]
    NDS = np.flatnonzero(Fn == 1)
    nrm = np.linalg.norm(PopObj[NDS], axis=1)
    cs = np.clip(_cos_sim(PopObj[NDS], np.eye(M)), -1, 1)
    perp = nrm[:, None] * np.sqrt(1 - np.nan_to_num(cs) ** 2)
    Extreme = NDS[np.argmin(perp, axis=0)]
    nonExt = ~np.isin(np.arange(len(Fn)), Extreme)
    Last = Fn == Fn.max()
    Choose = np.ones(len(Fn), bool)
    while Choose.sum() > N:
        Remain = np.flatnonzero(Choose & Last & nonExt)
        if len(Remain) == 0:
            Remain = np.flatnonzero(Choose & Last)                     # guard: only extremes left
        d = np.sort(Dis[np.ix_(Remain, np.flatnonzero(Choose))], axis=1)
        d2 = d[:, 1] if d.shape[1] > 1 else np.full(len(d), np.inf)
        fit = theta * (d[:, 0] + 0.1 * d2) + (1 - theta) * App[Remain]
        Choose[Remain[int(np.argmin(fit))]] = False
    idx = Next[Choose]
    App = App[Choose]
    Ds = np.sort(Dis[np.ix_(Choose, Choose)], axis=1)
    Crowd = Ds[:, 0] + 0.1 * (Ds[:, 1] if Ds.shape[1] > 1 else 0)
    return X[idx], F[idx], FrontNo[idx], App, Crowd


def run_lmpfe(problem, ref_dirs, X0, max_evals, seed, trace=None, trace_every=None, fPFE=0.1, K=5):
    rng = np.random.default_rng(seed)
    xl, xu = np.asarray(problem.xl, float), np.asarray(problem.xu, float)
    X = np.asarray(X0, float).copy(); F = _evaluate(problem, X); N = len(X); n_eval = N
    M = F.shape[1]
    FrontNo = nd_sort(F)
    Center, R = _lm_adaptive_division(F, K, rng)
    P = np.ones((len(R), M))
    App, Dis = _lm_subfitness(F, P, Center, R)
    Ds = np.sort(Dis, axis=1); Crowd = Ds[:, 0] + 0.1 * Ds[:, 1]
    theta = 0.8; preApp, preCrowd = App.mean(), Crowd.mean()
    period = int(np.ceil(fPFE * np.ceil(max_evals / N)))
    nxt = trace_every or np.inf
    while n_eval < max_evals:
        pool = _tournament(rng, N, FrontNo, -theta * Crowd - (1 - theta) * App)
        Xo = operator_ga(X[pool], xl, xu, rng)[: max_evals - n_eval]
        Fo = _evaluate(problem, Xo); n_eval += len(Xo)
        if int(np.ceil(n_eval / N)) % period == 0 or fPFE == 0:
            Center, R = _lm_adaptive_division(F, K, rng)
            P = _lm_subgfm(F, Center, R, FrontNo)
        X, F, FrontNo, App, Crowd = _lm_env(np.vstack([X, Xo]), np.vstack([F, Fo]), P, theta, N, Center, R)
        a, c = App.mean(), Crowd.mean()
        with np.errstate(all="ignore"):
            Z = abs(a - preApp) / abs(preApp) - abs(c - preCrowd) / abs(preCrowd)
        if np.isfinite(Z) or np.isinf(Z):
            theta = 1 - np.exp(-np.exp(Z)) if not np.isnan(Z) else theta   # guard: 0/0
        preApp, preCrowd = a, c
        if trace is not None and n_eval >= nxt:
            trace(n_eval, F); nxt += trace_every
    return X, F, n_eval


# =============================================================================== RVEA-iGNG
GNG = dict(MaxIt=50, L=50, eb=0.2, en=0.006, alpha=0.5, delta=0.995, T=50)


def _angles(A, B):
    with np.errstate(invalid="ignore"):
        return np.arccos(np.clip(_cos_sim(A, B), -1.0, 1.0))


def _nanargmin_rows(A):
    B = np.where(np.isnan(A), np.inf, A)
    return np.argmin(B, axis=1)


class _Net:
    pass


def _gng_step(net, x, maxsize, nx_counter, extra=True):
    """One GNG sample (the shared body of InitilizeGrowingGasNet / TrainGrowingGasNet)."""
    w, E, C, t = net.w, net.E, net.C, net.t
    d = np.linalg.norm(w - x, axis=1)
    order = np.argsort(d, kind="stable"); s1, s2 = int(order[0]), int(order[1])
    t[s1, :] += 1; t[:, s1] += 1
    E[s1] += d[s1] ** 2
    w[s1] += GNG["eb"] * (x - w[s1])
    for j in np.flatnonzero(C[s1] == 1):
        w[j] += GNG["en"] * (x - w[j])
    C[s1, s2] = C[s2, s1] = 1; t[s1, s2] = t[s2, s1] = 0
    C[t > GNG["T"]] = 0
    alone = C.sum(axis=0) == 0
    if alone.any():
        k = ~alone
        w, E, C, t = w[k], E[k], C[np.ix_(k, k)], t[np.ix_(k, k)]
        if extra:
            net.ageSumBefore, net.flag = net.ageSumBefore[k], net.flag[k]
    if nx_counter % GNG["L"] == 0 and len(w) < maxsize:
        q = int(np.argmax(E)); f = int(np.argmax(C[:, q] * E))
        r = len(w)
        w = np.vstack([w, (w[q] + w[f]) / 2])
        C = np.pad(C, ((0, 1), (0, 1))); t = np.pad(t, ((0, 1), (0, 1)))
        C[q, f] = C[f, q] = 0; C[q, r] = C[r, q] = C[r, f] = C[f, r] = 1
        E = np.r_[E, 0.0]; E[q] *= GNG["alpha"]; E[f] *= GNG["alpha"]; E[r] = E[q]
        if extra:
            net.ageSumBefore = np.r_[net.ageSumBefore, 0.0]; net.flag = np.r_[net.flag, 0.0]
    E = GNG["delta"] * E
    net.w, net.E, net.C, net.t = w, E, C, t


def _gng_init(V, F, N, rng):
    Pop = F - F.min(axis=0)
    assoc = _nanargmin_rows(_angles(Pop, V))
    valid = np.unique(assoc)
    net = _Net()
    net.w = V[valid[:2]].copy() if len(valid) >= 2 else V[rng.permutation(N)[:2]].copy()
    M = V.shape[1]
    net.E = np.zeros(2); net.C = np.zeros((2, 2)); net.t = np.zeros((2, 2)); nx = 0
    for _ in range(GNG["MaxIt"]):
        for kk in range(2, len(valid)):
            nx += 1
            _gng_step(net, V[valid[kk]].copy(), N, nx, extra=False)
    net.nx = nx
    net.ageSumBefore = np.array([net.t[i, net.C[i] == 1].sum() for i in range(len(net.w))])
    net.flag = np.zeros(len(net.w))
    return net


def _boundary_push(w, C):
    out = []
    for i in range(len(w)):
        nb = np.flatnonzero(C[i] == 1)
        rows = np.r_[i, nb]
        if (np.argmin(w[rows], axis=0) == 0).any() or (np.argmax(w[rows], axis=0) == 0).any():
            out.append(i)
    for s in out:
        nb = np.flatnonzero(C[s] == 1)
        if len(nb):                                                    # guard: no neighbours
            w[s] = w[s] - (w[nb].mean(axis=0) - w[s])
    w[w < 0] = 0.0
    return w


def _gng_train(V, temp1, net, scale, N, ArcObj, genFlag, zmin, gen, maxgen):
    ageSum = np.array([net.t[i, net.C[i] == 1].sum() for i in range(len(net.w))])
    net.flag = net.flag + (ageSum == net.ageSumBefore)
    net.ageSumBefore = ageSum
    maxN = 1.5; big = int(round(maxN * N))
    if gen <= round(0.9 * maxgen):
        maxIter, maxPZ = 1, maxN
        if len(net.w) == big:
            r = np.argsort(-net.flag, kind="stable")[:big - N]
            k = np.setdiff1d(np.arange(len(net.w)), r)
            net.w, net.E = net.w[k], net.E[k]
            net.C, net.t = net.C[np.ix_(k, k)], net.t[np.ix_(k, k)]
            net.ageSumBefore = net.ageSumBefore[k]; net.flag = np.zeros(N)
    else:
        if len(net.w) < big and genFlag is None:
            maxPZ, maxIter = maxN, 1
        else:
            maxPZ, maxIter = 1, 0
        if len(net.w) == big:
            maxPZ, maxIter = 1, 0; genFlag = gen
    if genFlag is None:
        for _ in range(maxIter):
            for kk in range(len(temp1)):
                net.nx += 1
                net.w = net.w / net.w.sum(axis=1, keepdims=True)
                _gng_step(net, temp1[kk], int(round(maxPZ * N)), net.nx, extra=True)
        net.w = net.w / net.w.sum(axis=1, keepdims=True)
        w = _boundary_push(net.w.copy(), net.C)
        V = w * scale
    if genFlag is not None and gen == genFlag:
        W1 = ArcObj - zmin
        with np.errstate(invalid="ignore", divide="ignore"):
            temp2 = W1 / W1.sum(axis=1, keepdims=True)
        w = _boundary_push(net.w.copy(), net.C)
        V = np.vstack([w * scale, temp2])
    return V, net, genFlag


def _rv_update_archive(Xa, Fa, MaxSize):
    _, ia = np.unique(Fa, axis=0, return_index=True)
    Xa, Fa = Xa[ia], Fa[ia]
    nd = nd_sort(Fa) == 1
    Xa, Fa = Xa[nd], Fa[nd]
    N = len(Fa)
    if N <= MaxSize:
        return Xa, Fa
    CA = (Fa - Fa.min(0)) / _safe_range(Fa.min(0), Fa.max(0))
    I = (CA[:, None, :] - CA[None, :, :]).max(axis=2)                 # I(i,j) = max(CA_i - CA_j)
    Cc = np.abs(I).max(axis=0)
    Cc = np.where(Cc > 0, Cc, 1.0)                                    # guard
    Fit = (-np.exp(-I / Cc[None, :] / 0.05)).sum(axis=0) + 1
    Choose = list(range(N))
    while len(Choose) > MaxSize:
        x = int(np.argmin(Fit[Choose]))
        Fit = Fit + np.exp(-I[Choose[x], :] / Cc[Choose[x]] / 0.05)
        del Choose[x]
    Xa, Fa = Xa[Choose], Fa[Choose]
    o = Fa - Fa.min(0); d = np.linalg.norm(o, axis=1)
    keep = d <= 10 * d.mean()
    return Xa[keep], Fa[keep]


def _rv_env(X, F, V, theta, net, Arch, N, scale, zmin, genFlag, gen, maxgen):
    nd = nd_sort(F) == 1
    X, F = X[nd], F[nd]
    d = np.linalg.norm(F - zmin, axis=1)
    keep = ~(d > 10 * d.mean())
    X, F = X[keep], F[keep]
    Xa, Fa = _rv_update_archive(np.vstack([Arch[0], X]), np.vstack([Arch[1], F]), 2 * N)
    WX, WF = np.vstack([X, Xa]), np.vstack([F, Fa])
    _, ia = np.unique(WF, axis=0, return_index=True)
    WX, WF = WX[ia], WF[ia]
    W = WF - zmin
    with np.errstate(invalid="ignore", divide="ignore"):
        W1 = W / scale
        temp1 = W1 / W1.sum(axis=1, keepdims=True)
    M = W.shape[1]
    if gen % int(np.ceil(0.1 * maxgen)) == 0 and gen <= maxgen:
        scale = Fa.max(0) - Fa.min(0)
    if len(temp1) > 2 and not np.isnan(temp1).any() and gen <= maxgen and genFlag is None:
        V, net, genFlag = _gng_train(V, temp1, net, scale, N, Fa, genFlag, zmin, gen, maxgen)
    cosV = _cos_sim(V, V); np.fill_diagonal(cosV, 0.0)
    with np.errstate(invalid="ignore"):
        gamma = np.nanmin(np.arccos(np.clip(cosV, -1, 1)), axis=1)
    Ang = _angles(W, V)
    assoc = _nanargmin_rows(Ang)
    Next = np.full(len(V), -1)
    norms = np.linalg.norm(W, axis=1)
    for i in np.unique(assoc):
        cur = np.flatnonzero(assoc == i)
        with np.errstate(invalid="ignore", divide="ignore"):
            APD = (1 + M * theta * Ang[cur, i] / gamma[i]) * norms[cur]
        APD = np.where(np.isnan(APD), np.inf, APD)
        Next[i] = cur[int(np.argmin(APD))]
    sel = np.unique(Next[Next >= 0])
    X, F = WX[sel], WF[sel]
    if len(F) > N:
        T = F - zmin
        Choose = np.zeros(len(T), bool)
        Choose[np.argmin(T, axis=0)] = True; Choose[np.argmax(T, axis=0)] = True
        while Choose.sum() < N:
            ind = np.flatnonzero(~Choose); cho = np.flatnonzero(Choose)
            md = _pdist(T[ind], T[cho]).min(axis=1)
            Choose[ind[int(np.argmax(md))]] = True
        X, F = X[Choose], F[Choose]
    return X, F, net, V, (Xa, Fa), scale, genFlag


def run_rveaigng(problem, ref_dirs, X0, max_evals, seed, trace=None, trace_every=None, alpha=2.0):
    rng = np.random.default_rng(seed)
    xl, xu = np.asarray(problem.xl, float), np.asarray(problem.xu, float)
    V = np.asarray(ref_dirs, float).copy()
    X = np.asarray(X0, float).copy(); F = _evaluate(problem, X); N = len(V); n_eval = len(X)
    net = _gng_init(V, F, N, rng)
    Arch = _rv_update_archive(X, F, N)
    scale = np.ones(F.shape[1]); zmin = F.min(axis=0); genFlag = None
    maxgen = int(np.ceil(max_evals / N))
    nxt = trace_every or np.inf
    while n_eval < max_evals:
        pool = rng.integers(0, len(X), N)
        Xo = operator_ga(X[pool], xl, xu, rng)[: max_evals - n_eval]
        Fo = _evaluate(problem, Xo); n_eval += len(Xo)
        zmin = np.minimum(zmin, Fo.min(axis=0))
        gen = int(np.ceil(n_eval / N))
        X, F, net, V, Arch, scale, genFlag = _rv_env(np.vstack([X, Xo]), np.vstack([F, Fo]), V,
                                                    (n_eval / max_evals) ** alpha, net, Arch, N, scale,
                                                    zmin, genFlag, gen, maxgen)
        if trace is not None and n_eval >= nxt:
            trace(n_eval, F); nxt += trace_every
    return X, F, n_eval


RUNNERS = {"PREA": run_prea, "LMPFE": run_lmpfe, "RVEA-iGNG": run_rveaigng}
