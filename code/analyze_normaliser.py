"""Point 4 check (PREREGISTRATION_P4.md and _ADDENDUM.md). Usage: python analyze_normaliser.py [CORE]"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from analyze_heldout import holm

d = pd.read_csv("results/heldout_raw.csv")
d = d[d.status == "ok"].drop_duplicates(["problem", "algorithm", "seed"], keep="last")
MARGIN = 0.01
CORE = sys.argv[1] if len(sys.argv) > 1 else "KOA-II-PopGuide"


def compare(A, B, ind, low):
    rows, rel = [], []
    for p in sorted(d.problem.unique()):
        v = d[d.problem == p].pivot(index="seed", columns="algorithm", values=ind)
        if A not in v or B not in v:
            continue
        v = v[[A, B]].dropna()
        pv = 1.0 if np.allclose(v[A], v[B]) else wilcoxon(v[B], v[A]).pvalue
        diff = (v[A] - v[B]) if low else (v[B] - v[A])
        den = abs(v[A].mean()) or abs(v[B].mean()) or 1.0   # mean of A; B only if A's mean is 0
        rel.append(diff / den)
        rows.append(dict(problem=p, mean_A=v[A].mean(), mean_B=v[B].mean(), p=pv,
                         B_better=diff.mean() > 0, rel_diff_pct=100 * diff.mean() / den))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    t["outcome_B"] = np.where(t.p_holm >= .05, "tie", np.where(t.B_better, "win", "loss"))
    return t, pd.concat(rel)


ok = True
for A, B, decide in [(CORE, CORE + "-SF", True), ("NSGA3-DE", "NSGA3-DE-SF", False),
                     ("NSGA3-DE", CORE, False), ("NSGA3-DE-SF", CORE + "-SF", False)]:
    print(f"\n===== {B}  vs  {A}" + ("   [DECISION]" if decide else "   [reported only]"))
    for ind, low in [("HV", False), ("IGDplus", True), ("IGD", True)]:
        t, rel = compare(A, B, ind, low)
        w, l = (t.outcome_B == "win").sum(), (t.outcome_B == "loss").sum()
        p_ni = wilcoxon(rel + MARGIN, alternative="greater").pvalue
        line = (f"--- {ind}: {B} W/T/L {w}/{len(t)-w-l}/{l}; pooled median rel. diff "
                f"{100*np.median(rel):+.3f}%; non-inferiority (margin 1%) p = {p_ni:.2g}")
        if decide and ind != "IGD":
            met = l == 0 and p_ni < 0.05
            ok &= met
            line += f" -> {'met' if met else 'NOT met'}"
        print(line)
        print(t[["problem", "mean_A", "mean_B", "rel_diff_pct", "p_holm", "outcome_B"]]
              .to_string(index=False, float_format="%.4g"))
print(f"\nVERDICT point 4 for {CORE}:", "ADOPT the scale-free normaliser" if ok
      else "KEEP pymoo's normaliser; claim exact scale invariance only for the idealised normaliser")
