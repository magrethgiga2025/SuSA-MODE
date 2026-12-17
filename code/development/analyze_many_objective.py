"""
analyze_many_objective.py
=========================
Statistics + LaTeX table for results/many_objective_raw.csv
(problems x M in {3,5,8,10} x all algorithms in config.ALGORITHMS x 30 seeds).

For each indicator (IGD, HV): KOA vs every baseline on every (problem, M), paired by
seed (a seed is dropped from a pair if either run failed), Wilcoxon signed-rank test,
Holm correction across ALL (problem x M x baseline) comparisons of that indicator,
alpha = 0.05. The number of comparisons is printed and written into the caption
(it was 96 with 6 baselines; it becomes 128 with 8).

Usage (from code/):  python analyze_many_objective.py [--metric IGD HV]
Output: results/many_objective_tables.tex, results/many_objective_tests.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import ALGORITHMS
# The paper's KOA is the code label KOA-II; "KOA" in config is the earlier v3 algorithm.
REF = "KOA-II"
BASELINES = ["NSGA-II", "NSGA-III", "MOEA/D", "RVEA", "AGE-MOEA2", "CMOPSO", "SMS-EMOA", "GDE3"]
LABEL = {REF: "KOA"}
from utils.stats import holm_correction

warnings.filterwarnings("ignore", category=RuntimeWarning)
RAW = ROOT / "results" / "many_objective_raw.csv"
HIGHER = {"HV": True, "IGD": False}
SYM = {"+": "^{+}", "-": "^{-}", "=": "^{\\approx}"}


def fmt(v):
    a = abs(v)
    return (f"{v:.3f}" if a < 10 else f"{v:.2f}" if a < 100 else
            f"{v:.1f}" if a < 1000 else f"{v:.0f}")


def run_tests(df, metric):
    base = [a for a in BASELINES if a in set(df.algorithm)]
    rows = []
    for (prob, M), g in df.groupby(["problem", "M"], sort=False):
        k = g[g.algorithm == REF].set_index("seed")[metric]
        for a in base:
            b = g[g.algorithm == a].set_index("seed")[metric]
            common = k.index.intersection(b.index)
            x, y = k.loc[common].to_numpy(float), b.loc[common].to_numpy(float)
            if len(common) < 2 or np.allclose(x, y):
                p = 1.0
            else:
                p = wilcoxon(x, y, zero_method="wilcox").pvalue
            koa_better = x.mean() > y.mean() if HIGHER[metric] else x.mean() < y.mean()
            rows.append(dict(problem=prob, M=M, baseline=a, n_pairs=len(common),
                             koa_mean=x.mean(), base_mean=y.mean(), p=p,
                             koa_better=koa_better))
    t = pd.DataFrame(rows)
    t["reject"] = holm_correction(t.p.to_numpy())
    t["symbol"] = np.where(~t.reject, "=", np.where(t.koa_better, "+", "-"))
    t["metric"] = metric
    return t


def latex_table(df, t, metric, n_runs):
    algs = [a for a in BASELINES if a in set(df.algorithm)] + [REF]
    means = df.groupby(["problem", "M", "algorithm"])[metric].mean()
    word = "higher" if HIGHER[metric] else "lower"
    cap = (f"Mean {metric} ({word} is better) over ${n_runs}$ runs for "
           "$M\\in\\{3,5,8,10\\}$ objectives. The best mean in each row is shown in bold. "
           "$^+$: KOA significantly better than the corresponding baseline; $^-$: KOA "
           "significantly worse; $^\\approx$: statistically equivalent (Holm-corrected "
           f"Wilcoxon signed-rank test over the ${len(t)}$ comparisons, $\\alpha=0.05$).")
    L = ["\\begin{table*}[!htbp]", f"\\caption{{{cap}}}",
         f"\\label{{tab:manyobj_{metric.lower()}}}", "\\centering",
         "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{1.05}",
         "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}ll" + "c" * len(algs) + "@{}}", "\\hline",
         "\\textbf{Problem} & $M$ & " + " & ".join(f"\\textbf{{{LABEL.get(a, a)}}}" for a in algs) + " \\\\",
         "\\hline"]
    problems = list(dict.fromkeys(df.problem))
    for pi, prob in enumerate(problems):
        for mi, M in enumerate(sorted(df[df.problem == prob].M.unique())):
            vals = {a: means.get((prob, M, a), np.nan) for a in algs}
            finite = [v for v in vals.values() if np.isfinite(v)]
            best = (max if HIGHER[metric] else min)(finite) if finite else np.nan
            cells = []
            for a in algs:
                v = vals[a]
                if not np.isfinite(v):
                    cells.append("--"); continue
                num = fmt(v)
                num = f"\\mathbf{{{num}}}" if np.isclose(v, best) else num
                sym = ""
                if a != REF:
                    s = t[(t.problem == prob) & (t.M == M) & (t.baseline == a)].symbol
                    sym = SYM[s.iloc[0]] if len(s) else ""
                cells.append(f"${num}{sym}$")
            label = prob if mi == 0 else ""
            L.append(f"{label} & {M} & " + " & ".join(cells) + " \\\\")
        L.append("\\hline")
    L += ["\\end{tabular}%", "}", "\\end{table*}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=["IGD", "HV"], choices=list(HIGHER))
    a = ap.parse_args()
    df = pd.read_csv(RAW)
    ok = df.status.astype(str).eq("ok")
    if (~ok).any():
        print(f"Dropping {(~ok).sum()} failed runs (their seeds are dropped from the pairs).")
    df = df[ok & df.algorithm.isin(BASELINES + [REF])]
    missing = [x for x in BASELINES + [REF] if x not in set(df.algorithm)]
    if missing:
        print(f"NOTE: no results yet for {missing}; they are left out of the tables.")
    n_runs = int(df.groupby(["problem", "M", "algorithm"]).seed.nunique().max())

    tex, tests = [], []
    for m in a.metric:
        t = run_tests(df, m)
        tests.append(t)
        tex.append(latex_table(df, t, m, n_runs))
        print(f"\n{m}: {len(t)} comparisons. W/T/L of KOA per baseline:")
        for b, g in t.groupby("baseline", sort=False):
            print(f"  vs {b:<10} {(g.symbol == '+').sum()}/{(g.symbol == '=').sum()}/"
                  f"{(g.symbol == '-').sum()}")
    pd.concat(tests).to_csv(ROOT / "results" / "many_objective_tests.csv", index=False)
    (ROOT / "results" / "many_objective_tables.tex").write_text(
        "% Generated by analyze_many_objective.py (needs \\usepackage{graphicx})\n\n"
        + "\n".join(tex))
    print("\nWritten: results/many_objective_tables.tex, results/many_objective_tests.csv")


if __name__ == "__main__":
    main()
