"""
E4 analysis (PREREGISTRATION_E3_E4.md): does rescaling the objectives change the run?
Reads results/e4_raw.csv and results/e4_trace/, writes results/e4_verdicts.txt.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ALGS = ["SuSA-MODE", "SuSA-MODE-pymoo", "SuSA-MODE-PD", "SuSA-MODE-TCHraw", "SuSA-MODE-TCHnorm", "SuSA-MODE-FIX"]
TR = Path("results/e4_trace")
d = pd.read_csv("results/e4_raw.csv")
d = d[d.status == "ok"].drop_duplicates(["problem", "algorithm", "seed", "scale"], keep="last")


def first_diff(p, a, s, sc):
    try:
        A = np.load(TR / f"{p}__{a}__{s}__none.npy"); B = np.load(TR / f"{p}__{a}__{s}__{sc}.npy")
    except FileNotFoundError:
        return np.nan
    dif = np.nonzero(A != B)[0]
    return -1 if len(dif) == 0 else int(dif[0])        # -1 = identical in every generation


rows = []
base = d[d.scale == "none"].set_index(["problem", "algorithm", "seed"])
for sc in ("pow2", "gen"):
    for _, r in d[d.scale == sc].iterrows():
        k = (r.problem, r.algorithm, r.seed)
        if k not in base.index:
            continue
        b = base.loc[k]
        rows.append(dict(problem=r.problem, algorithm=r.algorithm, seed=r.seed, scale=sc,
                         first_diff=first_diff(r.problem, r.algorithm, r.seed, sc),
                         dHV=abs(r.HV - b.HV) / abs(b.HV) if b.HV else abs(r.HV - b.HV),
                         dIGDp=abs(r.IGDplus - b.IGDplus) / abs(b.IGDplus) if b.IGDplus else abs(r.IGDplus - b.IGDplus)))
E = pd.DataFrame(rows); E.to_csv("results/e4_sensitivity.csv", index=False)

L = ["E4 PRE-REGISTERED RULES (PREREGISTRATION_E3_E4.md)\n",
     "Share of runs identical to the unscaled run in every generation, and median first differing generation:"]
for sc in ("pow2", "gen"):
    g = E[E.scale == sc].groupby("algorithm")
    tab = pd.DataFrame({"identical": g.first_diff.apply(lambda x: (x == -1).mean()),
                        "median_first_diff": g.first_diff.apply(lambda x: np.median(x[x >= 0]) if (x >= 0).any() else np.nan),
                        "median_dHV_%": g.dHV.median() * 100, "median_dIGD+_%": g.dIGDp.median() * 100}).reindex(ALGS)
    L.append(f"\n-- factors {sc}\n" + tab.round(4).to_string())

ok1 = bool((E[(E.scale == "pow2") & (E.algorithm == "SuSA-MODE")].first_diff == -1).all())
L.append(f"\n[E4-1] SuSA-MODE bit-identical under power-of-two factors in every run: {ok1} -> "
         + ("MET: exact scale invariance holds for the implementation" if ok1 else "NOT MET: claim invariance only up to rounding"))


def sens_test(A, B, sc, col):
    """one-sided: sensitivity of B larger than that of A (paired by problem and seed)."""
    x = E[(E.scale == sc) & (E.algorithm == A)].set_index(["problem", "seed"])[col]
    y = E[(E.scale == sc) & (E.algorithm == B)].set_index(["problem", "seed"])[col]
    j = x.index.intersection(y.index); diff = (y.loc[j] - x.loc[j]).to_numpy()
    if not np.any(diff != 0):
        return 1.0, 0.0
    return wilcoxon(diff, alternative="greater", zero_method="zsplit").pvalue, float(np.median(diff))


for B in ("SuSA-MODE-TCHraw", "SuSA-MODE-pymoo", "SuSA-MODE-PD", "SuSA-MODE-TCHnorm"):
    for col in ("dHV", "dIGDp"):
        p, m = sens_test("SuSA-MODE", B, "gen", col)
        L.append(f"[E4-2] general factors, {col}: {B} more scale-sensitive than SuSA-MODE?  p = {p:.2g}  (median extra change {100*m:.3f} %)"
                 + ("  -> yes" if p < .05 else "  -> not shown"))
for col in ("dHV", "dIGDp"):
    x = E[(E.scale == "gen") & (E.algorithm == "SuSA-MODE")][col]
    y = E[(E.scale == "gen") & (E.algorithm == "SuSA-MODE-FIX")][col]
    L.append(f"[E4-3] general factors, {col}: median change SuSA-MODE {100*x.median():.3f} %  vs fixed F/CR {100*y.median():.3f} % (reported)")
txt = "\n".join(L); open("results/e4_verdicts.txt", "w").write(txt + "\n"); print(txt)
