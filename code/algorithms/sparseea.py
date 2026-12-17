"""
SparseEA (Tian, Zhang, Wang, Jin 2019, IEEE TEVC 23(2):380-393), Python port of the PlatEMO
implementation restricted to binary decision variables (feature selection: the real part Dec is
fixed at 1 and only the mask evolves). Revision point 15 baseline.

  Feature scores  every feature j is evaluated alone; its score is the non-dominated front number
                  of these D single-feature solutions (lower = better). With f1 = 1/D for all of
                  them this is the dense rank of the single-feature CV error.
  Initialisation  individual i switches on ceil(rand * D) features drawn by binary tournaments
                  on the scores (with replacement, so possibly fewer distinct features).
  Mating          binary tournament on (front number, -crowding distance), 2N parents -> N offspring.
  Crossover       with prob. 0.5 a feature in p1 but not p2 is switched off (tournament prefers
                  worse scores), otherwise a feature in p2 but not p1 is copied from p2
                  (tournament prefers better scores).
  Mutation        with prob. 0.5 one selected feature is switched off (prefers worse scores),
                  otherwise one unselected feature is switched on (prefers better scores).
  Survival        duplicates (equal objective vectors) removed, then NSGA-II non-dominated sorting
                  and crowding distance.

Budget. The D single-feature evaluations are NOT counted in the 10,000-evaluation budget
(they are computed with FS2Problem.cv_error, which does not increment n_evals). This favours
SparseEA and is stated in the paper. The search itself uses N * n_gen counted evaluations,
the same as every other algorithm (initial population included).

Variant SparseEA-SI: the same operators and scores, but the initial population is the shared
sparse initial population of all other algorithms (isolates SparseEA's initialisation).
An empty mask is repaired by switching on one feature chosen by a tournament on the scores.
"""
import numpy as np


def _nd_rank(F):
    """Front number (1 = non-dominated) of each row of F (minimisation)."""
    n = len(F); rank = np.zeros(n, int); left = np.arange(n); r = 1
    while len(left):
        G = F[left]
        dom = (np.all(G[:, None] <= G[None], 2) & np.any(G[:, None] < G[None], 2))  # dom[a,b]: a dominates b
        nd = ~dom.any(0)
        rank[left[nd]] = r; left = left[~nd]; r += 1
    return rank


def _crowding(F, rank):
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.flatnonzero(rank == r)
        if len(idx) <= 2:
            cd[idx] = np.inf; continue
        for m in range(F.shape[1]):
            o = idx[np.argsort(F[idx, m], kind="stable")]
            span = F[o[-1], m] - F[o[0], m]
            cd[o[0]] = cd[o[-1]] = np.inf
            if span > 0:
                cd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
    return cd


def _tournament(rng, n, *keys):
    """n binary tournaments over len(keys[0]) candidates; lexicographic minimisation of keys."""
    L = len(keys[0])
    a, b = rng.integers(0, L, n), rng.integers(0, L, n)
    pick = a.copy()
    undecided = np.ones(n, bool)
    for k in keys:
        k = np.asarray(k, float)
        better_b = undecided & (k[b] < k[a]); better_a = undecided & (k[a] < k[b])
        pick[better_b] = b[better_b]
        undecided &= ~(better_a | better_b)
    return pick


def _ts1(rng, cand, score):
    """One binary tournament among the candidate features (lower score wins); None if empty."""
    if len(cand) == 0:
        return None
    return cand[_tournament(rng, 1, score[cand])[0]]


def _survive(M, F, N):
    _, uni = np.unique(F, axis=0, return_index=True)      # delete duplicated objective vectors
    uni = np.sort(uni); M, F = M[uni], F[uni]
    if len(F) <= N:
        rank = _nd_rank(F); return M, F, rank, _crowding(F, rank)
    rank = _nd_rank(F); cd = _crowding(F, rank)
    keep = np.zeros(len(F), bool); r = 1
    while keep.sum() + (rank == r).sum() <= N:
        keep |= rank == r; r += 1
    last = np.flatnonzero(rank == r)
    keep[last[np.argsort(-cd[last], kind="stable")[:N - keep.sum()]]] = True
    M, F = M[keep], F[keep]
    rank = _nd_rank(F)
    return M, F, rank, _crowding(F, rank)


def run_sparseea(fs, seed, N=100, n_gen=100, init_X=None):
    """Returns the final population's masks (bool, n x D) and a small trace."""
    rng = np.random.default_rng(20_000 + seed)
    D = fs.n_var
    # feature scores from the D single-feature solutions (uncounted, see module docstring)
    err1 = np.empty(D)
    for j in range(D):
        m = np.zeros(D, bool); m[j] = True
        err1[j] = fs.cv_error(m)
    score = np.unique(err1, return_inverse=True)[1].astype(float) + 1.0   # dense rank = front number

    def repair(M):
        for i in np.flatnonzero(~M.any(1)):
            M[i, _tournament(rng, 1, score)[0]] = True
        return M

    def evaluate(M):
        return fs.evaluate(M.astype(float))               # counted; decode(x > 0.5) == mask

    if init_X is not None:
        M = np.asarray(init_X)[:N] > 0.5
    else:
        M = np.zeros((N, D), bool)
        for i in range(N):
            M[i, _tournament(rng, int(np.ceil(rng.random() * D)), score)] = True
    M = repair(M); F = evaluate(M)
    M, F, rank, cd = _survive(M, F, N)
    sizes = [float(M.sum(1).mean())]
    for _ in range(n_gen - 1):
        pool = _tournament(rng, 2 * N, rank, -cd)
        P1, P2 = M[pool[:N]], M[pool[N:]]
        O = P1.copy()
        for i in range(N):
            if rng.random() < 0.5:
                j = _ts1(rng, np.flatnonzero(P1[i] & ~P2[i]), -score)
                if j is not None: O[i, j] = False
            else:
                j = _ts1(rng, np.flatnonzero(~P1[i] & P2[i]), score)
                if j is not None: O[i, j] = P2[i, j]
            if rng.random() < 0.5:
                j = _ts1(rng, np.flatnonzero(O[i]), -score)
                if j is not None: O[i, j] = False
            else:
                j = _ts1(rng, np.flatnonzero(~O[i]), score)
                if j is not None: O[i, j] = True
        O = repair(O); FO = evaluate(O)
        M, F, rank, cd = _survive(np.vstack([M, O]), np.vstack([F, FO]), N)
        sizes.append(float(M.sum(1).mean()))
    return M, {"mean_size": np.array(sizes), "n_score_evals": D}
