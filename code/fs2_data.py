"""
Raw data loading for the leak-free feature-selection protocol (revision point 12).
Returns X with missing values left as NaN; imputation and scaling happen later,
inside each training fold only (fs2_problem.py).

Sources
  * scikit-learn built-ins: Wine, WDBC, Digits
  * CSV files (label in the last column) in DATA_DIRS: the 10 other current datasets
  * .mat files from the scikit-feature repository (X, Y): high-dimensional datasets
  * OpenML (fetched once, cached as CSV): pilot datasets
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIRS = [HERE / "data_fs", HERE.parent / "data_fs", Path.home() / "data_fs"]
BUILTIN = {"Wine": "load_wine", "WDBC": "load_breast_cancer", "Digits": "load_digits"}
OPENML = {"Dermatology": 35, "LSVT": 1484,          # pilot datasets
          "Arrhythmia": 5}                           # raw UCI data with its missing values (point 12)
CURRENT = ["Wine", "Vehicle", "WDBC", "Ionosphere", "SPECTF", "Sonar", "Digits", "Libras",
           "HillValley", "Musk1", "Semeion", "Arrhythmia", "Madelon"]
HIGHDIM = ["colon", "ALLAML", "GLIOMA", "Prostate_GE", "lung", "SMK_CAN_187", "TOX_171", "CLL_SUB_111"]
PILOT = ["Dermatology", "LSVT", "lymphoma", "nci9"]


def find_file(name, exts=(".csv", ".mat")):
    for d in DATA_DIRS:
        for e in exts:
            for cand in (d / f"{name}{e}", d / f"{name.lower()}{e}"):
                if cand.exists():
                    return cand
    return None


def _from_csv(path):
    df = pd.read_csv(path, header=None, low_memory=False)
    first = pd.to_numeric(df.iloc[0, :-1], errors="coerce")
    if first.isna().mean() > 0.5:                      # header row present
        df = pd.read_csv(path, low_memory=False)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    X = X.dropna(axis=1, how="all")                    # text columns (e.g. Musk1 names)
    y = pd.factorize(df.iloc[:, -1])[0]
    return X.to_numpy(float), y                        # NaN kept: no imputation here


def load_raw(name):
    """(X with NaN for missing values, y as 0..C-1)."""
    if name in BUILTIN:
        import sklearn.datasets as skd
        b = getattr(skd, BUILTIN[name])()
        return b.data.astype(float), b.target
    if name in OPENML:                                 # OpenML first: original raw data
        cache = DATA_DIRS[0] / f"{name}_openml.csv"
        if cache.exists():
            return _from_csv(cache)
    f = find_file(name)
    if name in OPENML:
        f = None
    if f is not None and f.suffix == ".mat":
        from scipy.io import loadmat
        m = loadmat(f)
        X = np.asarray(m["X"], float)
        y = pd.factorize(np.asarray(m["Y"]).ravel())[0]
        return X, y
    if f is not None:
        return _from_csv(f)
    if name in OPENML:
        from sklearn.datasets import fetch_openml
        b = fetch_openml(data_id=OPENML[name], as_frame=True, parser="auto")
        X = b.data.apply(pd.to_numeric, errors="coerce").to_numpy(float)
        y = pd.factorize(b.target)[0]
        out = DATA_DIRS[0]; out.mkdir(exist_ok=True)
        pd.DataFrame(np.column_stack([X, y])).to_csv(out / f"{name}_openml.csv", index=False, header=False)
        return X, y
    raise FileNotFoundError(f"{name}: not built in, no CSV/.mat in {[str(d) for d in DATA_DIRS]}")
