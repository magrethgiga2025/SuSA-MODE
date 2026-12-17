"""
Analysis of experiment E2 (revision point 3) with the decision rules fixed in
PREREGISTRATION_E2.md. Reads results/heldout_raw.csv and writes
results/heldout_tests.csv, results/heldout_ranks.csv, results/heldout_verdicts.txt
and results/heldout_table.tex.

Usage (from code/):  python analyze_heldout.py [results_dir]

Statistics
  * per problem: two-sided Wilcoxon signed-rank test on the 30 paired runs,
    A12 effect size;
  * Holm correction within one pre-defined group per indicator: all comparisons
    of KOA-S with the other 7 configurations on the 10 problems (70 tests);
  * a significant difference is a win or a loss of KOA-S according to the mean;
  * average Friedman ranks of the 8 configurations over the 10 problems.
Primary indicators: HV and IGD+ (Pareto compliant). IGD is reported only.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
REF = "KOA-S"
OTHERS = ["KOA-II", "KOA-S-ArchG-PopR2", "KOA-S-PopG-ArchR2", "KOA-S-NoArchive",
          "KOA-S-DEonly", "KOA-S-SBXonly", "KOA-S-NoAdapt"]
ALL = [REF] + OTHERS
IND = {"HV": False, "IGDplus": True, "IGD": True}          # True = lower is better
PRIMARY = ["HV", "IGDplus"]
MECH = {   # variant -> what removing it tests
    "KOA-S-DEonly":      "SBX (variant without SBX)",
    "KOA-S-SBXonly":     "archive-guided DE (variant without DE)",
    "KOA-S-NoAdapt":     "survival-based F/CR adaptation (fixed F=0.5, CR=0.9)",
    "KOA-S-PopG-ArchR2": "archive as source of the DE guide",
    "KOA-S-ArchG-PopR2": "archive in the second difference vector x_r2",
    "KOA-S-NoArchive":   "archive in reproduction at all (both uses)",
}


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y))


def main():
    d = pd.read_csv(os.path.join(RES, "heldout_raw.csv"))
    d = d[d.status == "ok"].drop_duplicates(["problem", "algorithm", "seed"], keep="last")
    probs = sorted(d.problem.unique())
    print(f"{len(d)} successful runs, {len(probs)} problems; runs per configuration:")
    print(d.groupby("algorithm").size().reindex(ALL).to_string())

    tests, ranks, out = [], [], []
    for ind, low in IND.items():
        rows = []
        for p in probs:
            piv = d[d.problem == p].pivot(index="seed", columns="algorithm", values=ind)
            for o in OTHERS:
                x = piv[[REF, o]].dropna()
                pv = 1.0 if np.allclose(x[REF], x[o]) else wilcoxon(x[REF], x[o]).pvalue
                better = x[REF].mean() < x[o].mean() if low else x[REF].mean() > x[o].mean()
                A = a12(x[o], x[REF]) if low else a12(x[REF], x[o])     # P(KOA-S better)
                rows.append(dict(indicator=ind, problem=p, other=o, n=len(x), p=pv,
                                 mean_KOA_S=x[REF].mean(), mean_other=x[o].mean(),
                                 KOA_S_better=better, A12_KOA_S_better=A))
        t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
        t["outcome"] = np.where(t.p_holm >= 0.05, "tie", np.where(t.KOA_S_better, "win", "loss"))
        tests.append(t)
        mean = d.groupby(["problem", "algorithm"])[ind].mean().unstack()[ALL]
        r = mean.rank(axis=1, ascending=low).mean()
        st = friedmanchisquare(*[mean[c] for c in ALL])
        for c in ALL:
            ranks.append(dict(indicator=ind, configuration=c, avg_rank=r[c],
                              friedman_stat=st.statistic, friedman_p=st.pvalue))
    T = pd.concat(tests); R = pd.DataFrame(ranks)
    T.to_csv(os.path.join(RES, "heldout_tests.csv"), index=False)
    R.to_csv(os.path.join(RES, "heldout_ranks.csv"), index=False)

    def wtl(ind, o):
        s = T[(T.indicator == ind) & (T.other == o)].outcome
        return (s == "win").sum(), (s == "tie").sum(), (s == "loss").sum()

    def rank(ind, c):
        return float(R[(R.indicator == ind) & (R.configuration == c)].avg_rank.iloc[0])

    out.append("PRE-REGISTERED DECISION RULES (PREREGISTRATION_E2.md), primary indicators HV and IGD+\n")
    # Rule 1: adopt KOA-S
    per = []
    for ind in PRIMARY:
        w, ti, l = wtl(ind, "KOA-II")            # wins of KOA-S over KOA-II
        ok = rank(ind, REF) <= rank(ind, "KOA-II") and l <= w
        per.append(ok)
        out.append(f"[Rule 1] {ind}: rank KOA-S {rank(ind, REF):.2f} vs KOA {rank(ind, 'KOA-II'):.2f}; "
                   f"KOA-S vs KOA W/T/L {w}/{ti}/{l} -> {'met' if ok else 'not met'}")
    out.append("  VERDICT: " + ("ADOPT KOA-S (simplified core)" if all(per) else
               "KEEP KOA (KOA-S not shown to be no worse)" if not any(per) else
               "MIXED: KOA-S meets the rule on one indicator only; report both and keep KOA") + "\n")

    # Rule 2: necessity of each mechanism
    for v, what in MECH.items():
        per = []
        for ind in PRIMARY:
            w, ti, l = wtl(ind, v)              # KOA-S wins = removing the mechanism hurts
            ok = rank(ind, v) > rank(ind, REF) and w > l
            per.append(ok)
            out.append(f"[Rule 2] {what}: {ind}: rank without {rank(ind, v):.2f} vs KOA-S {rank(ind, REF):.2f}; "
                       f"KOA-S W/T/L {w}/{ti}/{l} -> {'necessary' if ok else 'not shown necessary'}")
        verdict = ("NECESSARY" if all(per) else "NOT NECESSARY" if not any(per)
                   else "PARTIAL (necessary on one primary indicator only)")
        out.append(f"  VERDICT for {what}: {verdict}\n")

    out.append("Consequences fixed in advance (revision plan, point 3):")
    out.append("  - DE not necessary  -> drop archive-guided DE and claim C1; paper rests on C2.")
    out.append("  - adaptation not necessary -> remove it; report the success-signal study only as an experimental study.")
    out.append("  - SBX not necessary -> keep the DE-only core.")
    out.append("  - archive helps in neither role -> draw guides from the population; keep the archive only for AFFG.")
    txt = "\n".join(out)
    open(os.path.join(RES, "heldout_verdicts.txt"), "w").write(txt + "\n")
    print("\n" + txt)

    # LaTeX table: ranks and W/T/L of KOA-S against each configuration
    L = []
    for c in ALL:
        cells = [f"{rank(ind, c):.2f}" for ind in PRIMARY]
        if c == REF:
            cells += ["--", "--"]
        else:
            cells += ["%d/%d/%d" % wtl(ind, c) for ind in PRIMARY]
        L.append(c.replace("KOA-II", "KOA") + " & " + " & ".join(cells) + r" \\")
    open(os.path.join(RES, "heldout_table.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
