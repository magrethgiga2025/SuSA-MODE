"""
E5 analysis (revision points 16 and 17), as pre-registered in PREREGISTRATION_E5.md.

  python analyze_e5.py              # every group that has results
  python analyze_e5.py main many    # selected groups

Writes results/e5_<group>_tests.csv, results/e5_<group>_ranks.csv, results/e5_<group>_<indicator>.tex
and results/e5_verdicts.txt.

Statistics (point 17)
  per problem    two-sided Wilcoxon signed-rank on the 30 paired seeds, A12 effect size;
                 Holm correction within one family = one group x one indicator (all problems x baselines)
  across         Friedman test on problem means, Holm-adjusted comparisons with SuSA-MODE as control,
                 Nemenyi critical difference (for the CD diagrams);
                 Bayesian signed-rank test (Benavoli et al. 2017) on per-problem relative differences,
                 region of practical equivalence +-1 %
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, norm

RES = Path(__file__).resolve().parent / "results"
CORE, ALPHA, ROPE, MARGIN = "SuSA-MODE", 0.05, 0.01, 0.01
HIGHER = {"HV": True, "HVn": True, "IGD": False, "IGDplus": False}
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489}
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a); OUT.append(s); print(s)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))


def wx(x, y, alt="two-sided"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y, alternative=alt).pvalue)
    except ValueError:
        return 1.0


def bayes_signrank(d, rope=ROPE, n_samples=20000, seed=0):
    """Bayesian signed-rank test (Benavoli et al. 2017, JMLR 18:77) with a prior pseudo-observation
    at 0. d > 0 favours SuSA-MODE. Returns P(SuSA better), P(practically equivalent), P(other better)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate(([0.0], np.asarray(d, float)))
    w = rng.dirichlet(np.ones(len(z)), n_samples)
    s = z[:, None] + z[None, :]
    right, left = (s > 2 * rope).ravel(), (s < -2 * rope).ravel()
    W = (w[:, :, None] * w[:, None, :]).reshape(n_samples, -1)
    pr, pl = W[:, right].sum(1), W[:, left].sum(1)
    pm = 1.0 - pr - pl
    win = np.argmax(np.column_stack([pr, pm, pl]), axis=1)
    return [float((win == k).mean()) for k in range(3)]


def load(group):
    f = RES / f"e5_{group}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d.status == "ok"].drop_duplicates(["problem", "M", "algorithm", "seed"], keep="last")
    d["row"] = d.problem + "-M" + d.M.astype(str) if group == "many" else d.problem
    return d


def compare(d, group, inds):
    algs = [a for a in pd.unique(d.algorithm)]
    others = [a for a in algs if a != CORE]
    rows_order = list(pd.unique(d["row"]))
    tests = []
    for ind in inds:
        hi = HIGHER[ind]
        recs = []
        for r in rows_order:
            base = d[(d.row == r) & (d.algorithm == CORE)].set_index("seed")[ind]
            for a in others:
                o = d[(d.row == r) & (d.algorithm == a)].set_index("seed")[ind]
                s = base.index.intersection(o.index)
                if len(s) < 5:
                    continue
                x, y = base.loc[s].values, o.loc[s].values
                better = (np.mean(x) > np.mean(y)) if hi else (np.mean(x) < np.mean(y))
                recs.append(dict(group=group, indicator=ind, row=r, other=a, n=len(s),
                                 mean_core=np.mean(x), mean_other=np.mean(y), p=wx(x, y),
                                 A12=a12(x, y) if hi else a12(-x, -y), core_better=better))
        if not recs:
            continue
        t = pd.DataFrame(recs)
        t["p_holm"] = holm(t.p.values)                       # one family = group x indicator
        t["result"] = np.where(t.p_holm >= ALPHA, "tie", np.where(t.core_better, "win", "loss"))
        tests.append(t)
    T = pd.concat(tests) if tests else pd.DataFrame()
    T.to_csv(RES / f"e5_{group}_tests.csv", index=False)

    rank_rows = []
    for ind in inds:
        hi = HIGHER[ind]
        if T.empty or ind not in set(T.indicator):
            continue
        M = d.groupby(["row", "algorithm"])[ind].mean().unstack().dropna(axis=1, how="any")
        M = M.dropna()
        R = M.rank(axis=1, ascending=not hi)
        mr = R.mean().sort_values()
        k, n = M.shape[1], M.shape[0]
        pf = friedmanchisquare(*[M[c] for c in M.columns]).pvalue if k > 2 and n > 1 else np.nan
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        cd = Q05.get(k, np.nan) * se
        ctrl = [c for c in mr.index if c != CORE]
        pz = [2 * (1 - norm.cdf(abs(mr[c] - mr[CORE]) / se)) for c in ctrl]
        ph = dict(zip(ctrl, holm(pz)))
        t = T[T.indicator == ind]
        say(f"\n[{group}] {ind}: Friedman p = {pf:.3g}, n = {n} rows, k = {k}, Nemenyi CD = {cd:.2f}")
        say(f"  {'algorithm':16s} rank   W/T/L    p_Holm(vs core)  Bayes P(core better / equal / other better)")
        for a in mr.index:
            if a == CORE:
                say(f"  {a:16s} {mr[a]:5.2f}   control")
                rank_rows.append(dict(group=group, indicator=ind, algorithm=a, rank=mr[a], cd=cd, friedman_p=pf))
                continue
            u = t[t.other == a].result.value_counts()
            m2 = M[[CORE, a]]
            rel = (m2[CORE] - m2[a]) / np.maximum(np.maximum(m2[CORE].abs(), m2[a].abs()), 1e-12)
            rel = rel if hi else -rel
            pb = bayes_signrank(rel.values)
            say(f"  {a:16s} {mr[a]:5.2f}   {u.get('win', 0):2d}/{u.get('tie', 0):2d}/{u.get('loss', 0):2d}   "
                f"{ph[a]:9.3g}        {pb[0]:.2f} / {pb[1]:.2f} / {pb[2]:.2f}")
            rank_rows.append(dict(group=group, indicator=ind, algorithm=a, rank=mr[a], cd=cd, friedman_p=pf,
                                  p_holm_vs_core=ph[a], wins=u.get("win", 0), ties=u.get("tie", 0),
                                  losses=u.get("loss", 0), bayes_core=pb[0], bayes_rope=pb[1], bayes_other=pb[2]))
        latex_table(d, t, group, ind, rows_order, list(mr.index))
    pd.DataFrame(rank_rows).to_csv(RES / f"e5_{group}_ranks.csv", index=False)
    return T


def latex_table(d, t, group, ind, rows, algs):
    hi = HIGHER[ind]
    algs = [CORE] + [a for a in algs if a != CORE]
    g = d.groupby(["row", "algorithm"])[ind].agg(["mean", "std"])
    lines = [r"\begin{tabular}{@{}l" + "c" * len(algs) + "@{}}", r"\toprule",
             "Problem & " + " & ".join(a.replace("_", r"\_") for a in algs) + r" \\", r"\midrule"]
    for r in rows:
        vals = {a: g.loc[(r, a)] for a in algs if (r, a) in g.index}
        if not vals:
            continue
        best = (max if hi else min)(vals, key=lambda a: vals[a]["mean"])
        cells = []
        for a in algs:
            if a not in vals:
                cells.append("--"); continue
            m, s = vals[a]["mean"], vals[a]["std"]
            txt = f"{m:.4e} ({s:.1e})"
            if a == best:
                txt = r"\textbf{" + f"{m:.4e}" + "}" + f" ({s:.1e})"
            if a != CORE:
                res = t[(t.row == r) & (t.other == a)].result
                mark = {"win": "+", "loss": "-", "tie": r"\approx"}.get(res.iloc[0] if len(res) else "", "")
                txt += f"$^{{{mark}}}$" if mark else ""
            cells.append(txt)
        lines.append(r.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    wtl = []
    for a in algs[1:]:
        u = t[t.other == a].result.value_counts()
        wtl.append(f"{u.get('win', 0)}/{u.get('tie', 0)}/{u.get('loss', 0)}")
    lines += [r"\midrule", r"W/T/L & -- & " + " & ".join(wtl) + r" \\", r"\bottomrule", r"\end{tabular}"]
    (RES / f"e5_{group}_{ind}.tex").write_text("\n".join(lines) + "\n")


def verdicts(groups):
    say("\nPRE-REGISTERED E5 VERDICTS (PREREGISTRATION_E5.md)")
    for g, tag, inds in (("main", "E5-1", ("HV", "IGDplus")), ("many", "E5-4", ("HV", "HVn", "IGDplus"))):
        f = RES / f"e5_{g}_ranks.csv"
        if not f.exists():
            continue
        R = pd.read_csv(f)
        for ind in inds:
            r = R[R.indicator == ind]
            if r.empty:
                continue
            best = r.sort_values("rank").iloc[0].algorithm
            core_rank = r[r.algorithm == CORE]["rank"].iloc[0]
            better = r[(r.algorithm != CORE) & (r.p_holm_vs_core < ALPHA) & (r["rank"] < core_rank)]
            say(f"[{tag}] {g} {ind}: no algorithm ranks significantly better than SuSA-MODE (Holm, Friedman post hoc): "
                f"{'MET' if better.empty else 'NOT MET (' + ', '.join(better.algorithm) + ')'}; "
                f"SuSA-MODE rank {core_rank:.2f}, best mean rank: {best}")
    T = pd.read_csv(RES / "e5_main_tests.csv") if (RES / "e5_main_tests.csv").exists() else None
    if T is not None and len(T):
        for ind in ("HV", "IGDplus"):
            t = T[(T.indicator == ind) & (T.other == "NSGA3-DE-SF")].result.value_counts()
            w, l = t.get("win", 0), t.get("loss", 0)
            say(f"[E5-2] {ind}: SuSA-MODE vs NSGA3-DE-SF (same normaliser) W/T/L {w}/{t.get('tie', 0)}/{l} -> "
                f"{'gain beyond the normaliser' if w > l else 'no gain beyond the normaliser shown'}")
    d6 = load("dtlz6"); dm = load("main")
    if d6 is not None and dm is not None:
        a = dm[(dm.problem == "DTLZ6") & (dm.algorithm == CORE)].set_index("seed")
        b = d6[d6.algorithm == "SuSA-MODE-MID"].set_index("seed")
        s = a.index.intersection(b.index)
        for ind in ("IGDplus", "HV"):
            hi = HIGHER[ind]
            x, y = a.loc[s, ind].values, b.loc[s, ind].values
            rel = (y - x) / np.maximum(np.abs(x), 1e-12) * (1 if hi else -1)       # > 0: MID better
            p_ni = wx(rel + MARGIN, np.zeros_like(rel), "greater")
            say(f"[E5-3] DTLZ6 {ind}: midpoint repair vs clipping, median relative change {np.median(rel):+.3%}, "
                f"non-inferiority (1 %) p = {p_ni:.3g} -> {'result not caused by clipping' if p_ni < ALPHA else 'clipping matters'}")
        rows = []
        for alg in pd.unique(dm[dm.problem == "DTLZ6"].algorithm):
            rows.append((alg, dm[(dm.problem == "DTLZ6") & (dm.algorithm == alg)].IGDplus.mean()))
        rows.append(("SuSA-MODE-MID", b.IGDplus.mean()))
        say("  DTLZ6 mean IGD+ (lower is better): " + ", ".join(f"{a} {v:.4g}" for a, v in sorted(rows, key=lambda x: x[1])))


def sensitivity():
    d = load("sens")
    if d is None:
        return
    d["H"] = d.algorithm.str.extract(r"-H(\d+)")[0].astype(int)
    d["A"] = d.algorithm.str.extract(r"-A([\d.]+)")[0].astype(float)
    med = d.groupby(["problem", "H", "A"]).IGDplus.median().reset_index()
    base = med[(med.H == 5) & (med.A == 1.0)].set_index("problem").IGDplus
    med["rel_change_%"] = 100 * (med.IGDplus / med.problem.map(base) - 1)
    med.to_csv(RES / "e5_sens_summary.csv", index=False)
    say("\n[sens] median IGD+ change (%) relative to H = 5, N_A/N = 1.0, averaged over the six problems")
    say(med.groupby(["H", "A"])["rel_change_%"].mean().unstack().round(1).to_string())


def runtime():
    d = load("runtime")
    if d is None:
        return
    t = d.groupby(["algorithm", "problem"]).wall_seconds.median().unstack()
    t["median"] = t.median(axis=1)
    t.sort_values("median").round(1).to_csv(RES / "e5_runtime_summary.csv")
    say("\n[runtime] median wall time per run (s)")
    say(t.sort_values("median").round(1).to_string())


if __name__ == "__main__":
    groups = sys.argv[1:] or ["main", "many", "dtlz6", "sens", "runtime"]
    for g in ("main", "many"):
        if g in groups:
            d = load(g)
            if d is not None:
                compare(d, g, ["HV", "IGDplus", "IGD"] + (["HVn"] if g == "many" else []))
    verdicts(groups)
    if "sens" in groups:
        sensitivity()
    if "runtime" in groups:
        runtime()
    (RES / "e5_verdicts.txt").write_text("\n".join(OUT) + "\n")
