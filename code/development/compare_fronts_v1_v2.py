import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ALGS = ["KOA-II", "NSGA-II", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA2", "CMOPSO", "SMS-EMOA", "GDE3"]
WFG = ["WFG1", "WFG4", "WFG6", "WFG9"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); r = 0
    for i, k in enumerate(o):
        r = max(r, (len(p) - i) * p[k]); a[k] = min(1, r)
    return a


def load(f):
    d = pd.read_csv(f)
    return d[(d.status == "ok") & d.algorithm.isin(ALGS)].drop_duplicates(["problem", "algorithm", "seed"], keep="last")


old, new = load("results/raw_runs_v1_random_fronts.csv"), load("results/raw_runs.csv")
for ind, low in [("HV", False), ("IGD", True)]:
    print(f"\n=========== {ind} ===========")
    for name, d in [("old (random fronts)", old), ("new (fixed fronts)", new)]:
        mean = d.groupby(["problem", "algorithm"])[ind].mean().unstack()[ALGS]
        rank = mean.rank(axis=1, ascending=low)
        print(f"\n-- {name}: KOA rank on WFG problems:",
              {p: float(rank.loc[p, "KOA-II"]) for p in WFG},
              f"| Friedman avg rank over 16: KOA {rank['KOA-II'].mean():.2f}")
        print("   avg ranks:", rank.mean().round(2).to_dict())
        rows = []
        for b in ALGS[1:]:
            for p in sorted(d.problem.unique()):
                v = d[d.problem == p].pivot(index="seed", columns="algorithm", values=ind)[["KOA-II", b]].dropna()
                pv = 1.0 if np.allclose(v["KOA-II"], v[b]) else wilcoxon(v["KOA-II"], v[b]).pvalue
                better = v["KOA-II"].mean() < v[b].mean() if low else v["KOA-II"].mean() > v[b].mean()
                rows.append((b, p, pv, better))
        t = pd.DataFrame(rows, columns=["b", "p", "pv", "better"]); t["ph"] = holm(t.pv)
        t["o"] = np.where(t.ph >= .05, "T", np.where(t.better, "W", "L"))
        print("   KOA W/T/L (Holm over all 128 tests):",
              {b: "%d/%d/%d" % ((g.o == "W").sum(), (g.o == "T").sum(), (g.o == "L").sum()) for b, g in t.groupby("b")})
    print("\n   mean per WFG problem, old -> new:")
    for p in WFG:
        mo = old[old.problem == p].groupby("algorithm")[ind].mean()[ALGS]
        mn = new[new.problem == p].groupby("algorithm")[ind].mean()[ALGS]
        print(f"   {p}: " + "  ".join(f"{a}:{mo[a]:.4g}->{mn[a]:.4g}" for a in ALGS))
