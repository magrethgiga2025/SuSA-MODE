import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ALGS = ["KOA-II", "NSGA-II", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA2", "CMOPSO", "SMS-EMOA", "GDE3"]
def load(f):
    d = pd.read_csv(f); d = d[(d.problem == "WFG4") & (d.status == "ok") & d.algorithm.isin(ALGS)]
    return d.drop_duplicates(["M", "algorithm", "seed"], keep="last")
old, new = load("results/many_objective_raw_v1_random_fronts.csv"), load("results/many_objective_raw.csv")
print("WFG4 rows old/new:", len(old), len(new))
for ind, low in [("HV", False), ("IGD", True)]:
    print(f"\n===== WFG4 {ind}: KOA rank among 9 (old -> new), and KOA W/T/L vs the 8 baselines (p<0.05, unadjusted)")
    for M in (3, 5, 8, 10):
        out = []
        for name, d in (("old", old), ("new", new)):
            m = d[d.M == M].groupby("algorithm")[ind].mean().reindex(ALGS)
            r = m.rank(ascending=low)["KOA-II"]
            w = t = l = 0
            for b in ALGS[1:]:
                v = d[d.M == M].pivot(index="seed", columns="algorithm", values=ind)[["KOA-II", b]].dropna()
                p = 1 if np.allclose(v["KOA-II"], v[b]) else wilcoxon(v["KOA-II"], v[b]).pvalue
                good = v["KOA-II"].mean() < v[b].mean() if low else v["KOA-II"].mean() > v[b].mean()
                if p >= .05: t += 1
                elif good: w += 1
                else: l += 1
            out.append(f"{name}: rank {r:.0f}, W/T/L {w}/{t}/{l}, KOA mean {m['KOA-II']:.4g}")
        print(f"  M={M:2d}  " + "   |   ".join(out))
