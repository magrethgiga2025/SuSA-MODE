"""Follow-up E2b (PREREGISTRATION_E2_ADDENDUM.md): KOA vs KOA without archive in reproduction."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from analyze_heldout import holm, a12

A, B = "KOA-II", "KOA-II-PopGuide"
d = pd.read_csv("results/heldout_raw.csv")
d = d[(d.status == "ok") & d.algorithm.isin([A, B])].drop_duplicates(["problem", "algorithm", "seed"], keep="last")
print(d.groupby("algorithm").size().to_string(), "\n")
ok_all = True
for ind, low in [("HV", False), ("IGDplus", True), ("IGD", True)]:
    rows = []
    for p in sorted(d.problem.unique()):
        v = d[d.problem == p].pivot(index="seed", columns="algorithm", values=ind)[[A, B]].dropna()
        pv = 1.0 if np.allclose(v[A], v[B]) else wilcoxon(v[B], v[A]).pvalue
        better = v[B].mean() < v[A].mean() if low else v[B].mean() > v[A].mean()
        rows.append(dict(problem=p, mean_KOA=v[A].mean(), mean_NoArch=v[B].mean(), p=pv,
                         NoArch_better=better, A12=a12(v[A], v[B]) if low else a12(v[B], v[A])))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    t["outcome"] = np.where(t.p_holm >= .05, "tie", np.where(t.NoArch_better, "win", "loss"))
    w, l = (t.outcome == "win").sum(), (t.outcome == "loss").sum()
    rank_B = 1 + (~t.NoArch_better).mean(); rank_A = 3 - rank_B
    met = rank_B <= rank_A and l <= w
    if ind != "IGD": ok_all &= met
    print(f"--- {ind}: avg rank NoArchive {rank_B:.2f} vs KOA {rank_A:.2f}; "
          f"NoArchive W/T/L {w}/{(t.outcome=='tie').sum()}/{l}"
          + ("" if ind == "IGD" else f" -> {'met' if met else 'not met'}"))
    print(t[["problem", "mean_KOA", "mean_NoArch", "p_holm", "A12", "outcome"]].to_string(index=False, float_format="%.4g"))
print("\nVERDICT E2b:", "ADOPT KOA without archive in reproduction (archive kept for AFFG only)"
      if ok_all else "KEEP KOA unchanged")
r = pd.read_csv("results/heldout_ranks.csv")
print("\nE2 Friedman tests (context):")
print(r.groupby("indicator")[["friedman_stat", "friedman_p"]].first().to_string(float_format="%.4g"))
