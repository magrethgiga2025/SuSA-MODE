"""Ablation of KOA-II: full algorithm vs. one-component-removed variants."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

FULL = "KOA-II"
VARIANTS = ["KOA-II-Uniform", "KOA-II-PopGuide", "KOA-II-FixedAlloc", "KOA-II-NoAdapt", "KOA-II-DEonly", "KOA-II-SBXonly"]
ALGS = [FULL] + VARIANTS
d = pd.read_csv("results/raw_runs.csv")
d = d[d.algorithm.isin(ALGS)]
print("status:", d.status.value_counts().to_dict())
d = d[d.status == "ok"]

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj

rank_rows, wtl_rows, test_rows = [], [], []
for metric, higher in [("HV", True), ("IGD", False)]:
    means = d.groupby(["problem", "algorithm"])[metric].mean().unstack()[ALGS]
    ranks = means.rank(axis=1, ascending=not higher)
    stat, pf = friedmanchisquare(*[means[a] for a in ALGS])
    for a in ALGS:
        rank_rows.append(dict(Metric=metric, Variant=a, Avg_Rank=round(ranks[a].mean(), 3),
                              Friedman_p=pf, N_problems=len(means)))
    for v in VARIANTS:
        ps, better = [], []
        for prob in means.index:
            a = d[(d.problem == prob) & (d.algorithm == FULL)].set_index("seed")[metric]
            b = d[(d.problem == prob) & (d.algorithm == v)].set_index("seed")[metric]
            s = a.index.intersection(b.index); a, b = a[s], b[s]
            diff = a - b
            p = 1.0 if np.allclose(diff, 0) else wilcoxon(a, b).pvalue
            ps.append(p); better.append(a.median() > b.median() if higher else a.median() < b.median())
        padj = holm(ps)
        W = sum(pa < 0.05 and bt for pa, bt in zip(padj, better))
        L = sum(pa < 0.05 and not bt for pa, bt in zip(padj, better))
        wtl_rows.append(dict(Metric=metric, Variant=v, W=W, T=len(ps) - W - L, L=L))
        for prob, p0, pa, bt in zip(means.index, ps, padj, better):
            test_rows.append(dict(Metric=metric, Variant=v, Problem=prob, p=p0, p_holm=pa, full_better=bt))

R = pd.DataFrame(rank_rows); WTL = pd.DataFrame(wtl_rows)
R.to_csv("results/ablation_koa2_ranking.csv", index=False)
WTL.to_csv("results/ablation_koa2_wtl.csv", index=False)
pd.DataFrame(test_rows).to_csv("results/ablation_koa2_tests.csv", index=False)

print("\n--- Friedman average ranks (lower = better) ---")
print(R.pivot(index="Variant", columns="Metric", values="Avg_Rank").loc[ALGS].to_string())
print("Friedman p:", {m: f"{R[R.Metric==m].Friedman_p.iloc[0]:.2e}" for m in ["HV", "IGD"]})
print("\n--- W/T/L: full KOA-II vs variant (Holm-corrected, 16 problems) ---")
print(WTL.pivot(index="Variant", columns="Metric", values=["W", "T", "L"]).to_string())
