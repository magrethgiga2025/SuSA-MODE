"""
Leak-free bi-objective wrapper feature selection (revision point 12).

Per run (seed): stratified 70/30 outer split and stratified 5-fold inner folds, both fixed
by the seed and shared by all algorithms. Mean imputation and min-max scaling are fitted on
each inner training fold only (cached per fold). After the run, the preprocessing is refitted
on the whole outer training set and final subsets are evaluated on the untouched test set.

  f1 = |S| / D           f2 = inner 5-fold CV error of 5-NN on the selected features
Decoding: feature j selected iff x_j > 0.5; if none, the feature with the largest x_j.
Every call to evaluate() counts one classifier evaluation per solution (cache or not), so
every algorithm gets the same evaluation budget.
"""
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from fs2_data import load_raw


class Prep:
    """Mean imputation + min-max scaling fitted on one training set."""

    def __init__(self, X):
        self.mu = np.nanmean(X, axis=0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        Xi = self._impute(X)
        self.lo, hi = Xi.min(0), Xi.max(0)
        self.rng = np.where(hi > self.lo, hi - self.lo, 1.0)

    def _impute(self, X):
        X = X.copy(); m = np.isnan(X)
        if m.any():
            X[m] = np.take(self.mu, np.nonzero(m)[1])
        return X

    def __call__(self, X):
        return (self._impute(X) - self.lo) / self.rng


def decode(x):
    x = np.asarray(x)
    m = x > 0.5
    if not m.any():
        m = np.zeros(x.shape, bool); m[int(np.argmax(x))] = True
    return m


def sparse_init(D, n, seed, s_max=None):
    """Sparse start: each individual selects between 1 and s_max random features
    (values in (0.5, 1], the rest in [0, 0.5)). s_max = min(300, max(ceil(0.1 D), min(D, 5)))."""
    if s_max is None:
        s_max = int(min(300, max(np.ceil(0.1 * D), min(D, 5))))
    rng = np.random.default_rng(10_000 + seed)
    X = rng.uniform(0.0, 0.5, (n, D))
    for i in range(n):
        k = rng.integers(1, s_max + 1)
        X[i, rng.choice(D, k, replace=False)] = rng.uniform(0.5 + 1e-9, 1.0, k)
    return X


class FS2Problem:
    n_obj = 2

    def __init__(self, dataset, seed, test_size=0.3, k=5, folds=5):
        X, y = load_raw(dataset)
        self.dataset, self.seed, self.k = dataset, seed, k
        self.Xtr_raw, self.Xte_raw, self.ytr, self.yte = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
        self.n_var = X.shape[1]
        import warnings                                 # always 5 stratified folds (point 12); a class
        warnings.filterwarnings("ignore", message="The least populated class")   # smaller than 5 is spread
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        self.folds = []
        for a, b in cv.split(self.Xtr_raw, self.ytr):
            p = Prep(self.Xtr_raw[a])                         # fitted on the fold's training part only
            self.folds.append((p(self.Xtr_raw[a]), self.ytr[a], p(self.Xtr_raw[b]), self.ytr[b]))
        self.n_evals, self._cache = 0, {}

    def cv_error(self, m):
        key = m.tobytes()
        if key not in self._cache:
            acc = []
            for Xa, ya, Xb, yb in self.folds:
                clf = KNeighborsClassifier(n_neighbors=min(self.k, len(ya)), algorithm="brute")
                acc.append(clf.fit(Xa[:, m], ya).score(Xb[:, m], yb))
            self._cache[key] = 1.0 - float(np.mean(acc))
        return self._cache[key]

    def evaluate(self, X):
        X = np.atleast_2d(X)
        F = np.empty((len(X), 2))
        for i, x in enumerate(X):
            m = decode(x)
            F[i] = (m.sum() / self.n_var, self.cv_error(m))
        self.n_evals += len(X)
        return F

    def test_errors(self, masks, clf="knn"):
        """Preprocessing refitted on the whole outer training set; untouched test set."""
        p = Prep(self.Xtr_raw); Xa, Xb = p(self.Xtr_raw), p(self.Xte_raw)
        out = []
        for m in masks:
            if clf == "knn":
                c = KNeighborsClassifier(n_neighbors=self.k, algorithm="brute")
            elif clf == "svm":
                from sklearn.svm import LinearSVC; c = LinearSVC(dual="auto", max_iter=5000, random_state=0)
            else:
                from sklearn.ensemble import RandomForestClassifier
                c = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)
            out.append(1.0 - c.fit(Xa[:, m], self.ytr).score(Xb[:, m], self.yte))
        return np.array(out)


def as_pymoo(fs):
    from pymoo.core.problem import Problem

    class _P(Problem):
        def __init__(self):
            super().__init__(n_var=fs.n_var, n_obj=2, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *a, **k):
            out["F"] = fs.evaluate(X)
    return _P()


def nondominated(F):
    F = np.asarray(F); keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i] and (np.all(F <= F[i], 1) & np.any(F < F[i], 1)).any():
            keep[i] = False
    return np.flatnonzero(keep)


def final_front(fs, X):
    masks = np.unique(np.array([decode(x) for x in np.atleast_2d(X)]), axis=0)
    F = np.array([[m.sum() / fs.n_var, fs.cv_error(m)] for m in masks])
    nd = nondominated(F)
    masks, F = masks[nd], F[nd]
    o = np.argsort(F[:, 0])
    return masks[o], F[o]
