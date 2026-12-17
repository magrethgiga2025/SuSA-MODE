"""
Builds the per-problem and per-dataset tables of the supplementary material (Tables S1 to S17)
from the raw results, and writes them to supp_tables.tex.

  python make_supplement_tables.py RESULTS_E5 RESULTS_E5_MANY RESULTS_FS OUTDIR

RESULTS_E5       folder with e5_main.csv and e5_main_tests.csv
RESULTS_E5_MANY  folder with e5_many.csv and e5_many_tests.csv (after rescore_many_m3.py)
RESULTS_FS       folder with fs2_main_summary.csv
OUTDIR           where supp_tables.tex is written

Mean (standard deviation) over the 30 runs per cell; the +/-/~ marks and the W/T/L row come from
the Holm-corrected Wilcoxon tests that analyze_e5.py wrote (column "result"); the best mean of a
row over all 16 algorithms is set in bold. Column and row orders follow the submitted supplement.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R5, R5M, RFS, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)

NAME = {"AGE-MOEA2": "AGE-MOEA-II"}
MAIN_ROWS = ["LSMOP1", "LSMOP9", "MaF4", "MaF7", "ZDT1", "ZDT2", "ZDT3", "DTLZ1", "DTLZ2", "DTLZ4",
             "DTLZ6", "DTLZ7", "WFG1", "WFG4", "WFG6", "WFG9"]
MANY_ROWS = [f"{p}-M{m}" for m in (10, 8, 5, 3) for p in ("DTLZ2", "DTLZ7", "WFG4", "MaF4")]
# column orders of the two parts of each table, as in the submitted supplement
COLS = {
 ("main", "HV"): (["SMS-EMOA", "RVEA-iGNG", "LMPFE", "AR-MOEA", "PREA", "NSGA-III", "AGE-MOEA2"],
                  ["RVEA", "MOEA/D", "NSGA3-DE-SF", "NSGA-II", "GDE3", "MOEA/D-DE", "MOEA/D-FRRMAB", "CMOPSO"]),
 ("main", "IGDplus"): (["SMS-EMOA", "RVEA-iGNG", "LMPFE", "AR-MOEA", "NSGA-III", "PREA", "AGE-MOEA2"],
                       ["RVEA", "MOEA/D", "NSGA-II", "GDE3", "NSGA3-DE-SF", "MOEA/D-DE", "MOEA/D-FRRMAB", "CMOPSO"]),
 ("main", "IGD"): (["AR-MOEA", "LMPFE", "RVEA-iGNG", "NSGA-III", "SMS-EMOA", "AGE-MOEA2", "RVEA"],
                   ["MOEA/D", "NSGA3-DE-SF", "PREA", "GDE3", "NSGA-II", "MOEA/D-FRRMAB", "CMOPSO", "MOEA/D-DE"]),
 ("many", "HV"): (["PREA", "RVEA-iGNG", "AR-MOEA", "LMPFE", "NSGA-III", "RVEA", "AGE-MOEA2"],
                  ["SMS-EMOA", "MOEA/D", "NSGA3-DE-SF", "MOEA/D-DE", "MOEA/D-FRRMAB", "NSGA-II", "GDE3", "CMOPSO"]),
 ("many", "HVn"): (["PREA", "RVEA-iGNG", "AR-MOEA", "LMPFE", "NSGA-III", "RVEA", "AGE-MOEA2"],
                   ["SMS-EMOA", "MOEA/D", "NSGA3-DE-SF", "MOEA/D-DE", "MOEA/D-FRRMAB", "NSGA-II", "GDE3", "CMOPSO"]),
 ("many", "IGDplus"): (["PREA", "AR-MOEA", "RVEA-iGNG", "RVEA", "MOEA/D", "NSGA-III", "LMPFE"],
                       ["AGE-MOEA2", "SMS-EMOA", "NSGA3-DE-SF", "NSGA-II", "MOEA/D-DE", "MOEA/D-FRRMAB", "GDE3", "CMOPSO"]),
 ("many", "IGD"): (["RVEA-iGNG", "AR-MOEA", "PREA", "RVEA", "NSGA-III", "AGE-MOEA2", "LMPFE"],
                   ["MOEA/D", "SMS-EMOA", "NSGA3-DE-SF", "NSGA-II", "MOEA/D-FRRMAB", "GDE3", "MOEA/D-DE", "CMOPSO"]),
}
HIGHER = {"HV": True, "HVn": True, "IGD": False, "IGDplus": False}
LABEL = {"HV": "HV", "HVn": "HV$_n$", "IGD": "IGD", "IGDplus": "IGD$^+$"}
MARK = {"win": "$^{+}$", "loss": "$^{-}$", "tie": "$^{\\approx}$"}
TABLES = [("main", "HV"), ("main", "IGDplus"), ("main", "IGD"),
          ("many", "HV"), ("many", "HVn"), ("many", "IGDplus"), ("many", "IGD")]


def caption(grp, ind, part):
    what = {"HV": "HV", "HVn": "HV$_n$, the HV after normalisation by the ideal and nadir points of the reference front,",
            "IGD": "IGD", "IGDplus": "IGD$^+$"}[ind]
    where = ("on the 16 benchmark problems" + (" ($M\\le3$, higher is better)" if ind == "HV" else " (lower is better)")
             if grp == "main" else
             "on the 16 many-objective instances" + (" (higher is better)" if HIGHER[ind] else " (lower is better)"))
    return (f"{what} {where}. Mean (standard deviation) over 30 runs. $+$, $-$ and $\\approx$ mean that SuSA-MODE is "
            "significantly better, significantly worse or not significantly different (Wilcoxon signed-rank test, "
            f"Holm correction within the group and indicator). The best mean is in bold. Part {part} of 2.")


def fmt(v):
    s = f"{v:.4e}"
    return s


def build(grp, ind):
    folder = R5 if grp == "main" else R5M
    d = pd.read_csv(folder / f"e5_{grp}.csv")
    d = d[d.status == "ok"].copy()
    d["row"] = d.problem if grp == "main" else d.problem + "-M" + d.M.astype(str)
    t = pd.read_csv(folder / f"e5_{grp}_tests.csv")
    t = t[t.indicator == ind].set_index(["row", "other"]).result
    stat = d.groupby(["row", "algorithm"])[ind].agg(["mean", "std"])
    rows = MAIN_ROWS if grp == "main" else MANY_ROWS
    algs_all = ["SuSA-MODE"] + COLS[(grp, ind)][0] + COLS[(grp, ind)][1]
    assert sorted(algs_all) == sorted(d.algorithm.unique()), (grp, ind)
    best = {}
    for r in rows:
        m = {a: stat.loc[(r, a), "mean"] for a in algs_all}
        bv = max(m.values()) if HIGHER[ind] else min(m.values())
        best[r] = {a for a, v in m.items() if v == bv}
    out = []
    for part, cols in enumerate(COLS[(grp, ind)], start=1):
        cols = ["SuSA-MODE"] + cols
        lines = [r"\begin{table}[p]", r"\centering",
                 r"\caption{" + caption(grp, ind, part) + "}",
                 r"\label{tab:" + f"{grp}_{ind}_{part}" + "}",
                 r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}",
                 r"\resizebox{\linewidth}{!}{%",
                 r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
                 "Problem & " + " & ".join(NAME.get(a, a) for a in cols) + r" \\", r"\midrule"]
        for r in rows:
            cells = []
            for a in cols:
                mu, sd = stat.loc[(r, a), "mean"], stat.loc[(r, a), "std"]
                val = fmt(mu)
                if a in best[r]:
                    val = r"\textbf{" + val + "}"
                cell = f"{val} ({sd:.1e})"
                if a != "SuSA-MODE":
                    cell += MARK[t.loc[(r, a)]]
                cells.append(cell)
            lines.append(r.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
        wtl = ["--"]
        for a in cols[1:]:
            v = t.xs(a, level="other").value_counts()
            wtl.append(f"{v.get('win', 0)}/{v.get('tie', 0)}/{v.get('loss', 0)}")
        lines += [r"\midrule", "W/T/L & " + " & ".join(wtl) + r" \\", r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
        out.append("\n".join(lines))
    return out, stat, t


def fs_tables():
    s = pd.read_csv(RFS / "fs2_main_summary.csv")
    algs = ["SuSA-MODE", "NSGA-II", "GDE3", "SMS-EMOA", "SparseEA", "SparseEA-SI", "SuSA-MODE-DEonly"]
    head = ["SuSA-MODE", "NSGA-II", "GDE3", "SMS-EMOA", "SparseEA", "SparseEA-SI", "DE only"]
    D = s.groupby("dataset").D.first()
    order = list(D.sort_values().index)
    shown = {"HillValley": "Hill-Valley"}
    specs = [("med_test_HV", "Feature selection. Median test HV over 30 runs (higher is better)."),
             ("med_knee_test_err", "Feature selection. Median 5-NN test error of the knee subset over 30 runs (lower is better)."),
             ("phi_mean", "Feature selection. Stability estimate of Nogueira et al., averaged over the matched sizes "
                          "$k\\in\\{5,10,20,50\\}$ with $k\\le D/2$ (higher is better).")]
    out = []
    for col, cap in specs:
        P = s.pivot(index="dataset", columns="algorithm", values=col)
        lines = [r"\begin{table}[p]", r"\centering", r"\caption{" + cap + "}", r"\small",
                 r"\begin{tabular}{@{}lr" + "r" * len(algs) + "@{}}", r"\toprule",
                 "Dataset & $D$ & " + " & ".join(head) + r" \\", r"\midrule"]
        for i, ds in enumerate(order):
            if i == 13:
                lines.append(r"\midrule")
            vals = []
            for a in algs:
                v = P.loc[ds, a]
                txt = f"{v:.3f}"
                if txt == "-0.000":
                    txt = "$-$0.000"
                elif txt.startswith("-"):
                    txt = "$-$" + txt[1:]
                vals.append(txt)
            lines.append(shown.get(ds, ds).replace("_", r"\_") + f" & {int(D[ds]):,} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        out.append("\n".join(lines))
    return out, s


if __name__ == "__main__":
    parts = []
    for grp, ind in TABLES:
        p, _, _ = build(grp, ind)
        parts += p
    f, _ = fs_tables()
    parts += f
    (OUT / "supp_tables.tex").write_text("% generated by make_supplement_tables.py; do not edit by hand\n\n" + "\n".join(parts))
    print(f"wrote {OUT / 'supp_tables.tex'}: {len(parts)} tables")
