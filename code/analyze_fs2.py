"""
Point 15 (E6-E8): analysis of the main feature-selection study, as pre-registered in
PREREGISTRATION_POINT15.md. Reads results/fs2_main.csv and the saved fronts.

Writes  results/fs2_main_summary.csv   one row per dataset x algorithm (stability with CIs, medians)
        results/fs2_main_pairs.csv     per-dataset Wilcoxon tests of every algorithm against SuSA-MODE
        results/fs2_main_verdicts.txt  H1-H4 verdicts, W/T/L, Friedman ranks, diagnostics
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from fs2_metrics import nogueira_ci, matched_subset

RES = Path("results"); GROUP = "main"; CORE = "SuSA-MODE"
AFFG = "SuSA-MODE+AFFG-filter-band-0.2-0.1"
SIZES = (5, 10, 20, 50); ALPHA = 0.05; MARGIN = 0.01
d = pd.read_csv(RES / f"fs2_{GROUP}.csv")
d = d[d.status == "ok"].drop_duplicates(["dataset", "algorithm", "seed"], keep="last")
ALGS = [a for a in pd.unique(d.algorithm)]
DSS = list(pd.unique(d.dataset))


def load_runs(ds, alg):
    runs = []
    for f in sorted((RES / f"fs2_{GROUP}" / ds / alg).glob("s*.npz")):
        z = np.load(f); D = int(z["D"])
        runs.append(dict(m=np.unpackbits(z["masks"], axis=1)[:, :D].astype(bool), F=z["F_train"], D=D,
                         vr=z["vote_rank"] if "vote_rank" in z else None))
    return runs


def stab(runs, vote=False):
    out = {}
    if len(runs) < 2:
        return out
    D = runs[0]["D"]
    for k in SIZES:
        if k > D / 2:
            continue
        if vote:
            Z = np.zeros((len(runs), D), bool)
            for i, r in enumerate(runs):
                Z[i, r["vr"][:k]] = True
        else:
            Z = np.array([matched_subset(r["m"], r["F"], k) for r in runs])
        out[k] = nogueira_ci(Z)
    return out


rows = []
for ds in DSS:
    for alg in ALGS:
        g = d[(d.dataset == ds) & (d.algorithm == alg)]
        if not len(g):
            continue
        runs = load_runs(ds, alg)
        st, sv = stab(runs), stab(runs, vote=True)
        r = dict(dataset=ds, algorithm=alg, n=len(g), D=int(g.D.iloc[0]))
        for k, (phi, lo, hi) in st.items():
            r.update({f"phi{k}": phi, f"phi{k}_lo": lo, f"phi{k}_hi": hi})
        for k, (phi, lo, hi) in sv.items():
            r[f"vphi{k}"] = phi
        r["phi_mean"] = np.mean([v[0] for v in st.values()]) if st else np.nan
        r["vphi_mean"] = np.mean([v[0] for v in sv.values()]) if sv else np.nan
        for c in ("test_HV", "train_HV", "knee_test_err", "knee_test_err_svm", "knee_test_err_rf",
                  "vote_test_err", "vote_test_err_svm", "vote_test_err_rf", "knee_size", "n_front",
                  "n_evals", "eff_n_final", "acc_on", "acc_off", "wall_seconds"):
            if c in g:
                r[f"med_{c}"] = g[c].median()
        rows.append(r)
S = pd.DataFrame(rows); S.to_csv(RES / f"fs2_{GROUP}_summary.csv", index=False)
P = lambda col: S.pivot(index="dataset", columns="algorithm", values=col).reindex(DSS)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj


def wx(x, y, alt="two-sided"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y, alternative=alt).pvalue)
    except ValueError:
        return 1.0


# ---- per-dataset paired tests against the core (seeds are paired: same split, same folds)
METRICS = {"test_HV": +1, "knee_test_err": -1, "knee_test_err_svm": -1, "knee_test_err_rf": -1}
pr = []
for ds in DSS:
    base = d[(d.dataset == ds) & (d.algorithm == CORE)].set_index("seed")
    for met, sgn in METRICS.items():
        cmp = [a for a in ALGS if a != CORE]
        ps, recs = [], []
        for a in cmp:
            o = d[(d.dataset == ds) & (d.algorithm == a)].set_index("seed")
            s = base.index.intersection(o.index)
            x, y = base.loc[s, met], o.loc[s, met]
            ps.append(wx(x, y)); recs.append((a, len(s), sgn * (x.median() - y.median())))
        for (a, n, delta), p, pa in zip(recs, ps, holm(ps)):
            res = "tie" if pa >= ALPHA else ("win" if delta > 0 else "loss" if delta < 0 else "tie")
            pr.append(dict(dataset=ds, metric=met, other=a, n=n, core_minus_other=delta * sgn,
                           p=p, p_holm=pa, core_result=res))
PR = pd.DataFrame(pr); PR.to_csv(RES / f"fs2_{GROUP}_pairs.csv", index=False)

L = ["POINT 15 (E6-E8): MAIN FEATURE-SELECTION STUDY (PREREGISTRATION_POINT15.md)",
     f"datasets {len(DSS)}, algorithms {len(ALGS)}, ok runs {len(d)}",
     f"evaluations per run: min {d.n_evals.min()}, max {d.n_evals.max()} (budget 10,000)\n"]


def gain_test(a, b, label):
    """Stability of a vs b over datasets (dataset-level phi_mean), one-sided a > b, and the
    knee test-error non-inferiority of a vs b (median over seeds per dataset, margin 1 point)."""
    ph, te = P("phi_mean"), P("med_knee_test_err")
    m = ph[[a, b]].dropna()
    gain = (m[a] - m[b]); p_st = wx(m[a], m[b], "greater")
    t = te[[a, b]].dropna(); p_ni = wx(t[b] + MARGIN, t[a], "greater")
    ok = p_st < ALPHA and gain.mean() > 0 and p_ni < ALPHA
    L.append(f"{label}\n  stability gain mean {gain.mean():+.4f}, median {gain.median():+.4f}, "
             f"datasets better/worse {int((gain > 0).sum())}/{int((gain < 0).sum())}, one-sided p = {p_st:.3g}\n"
             f"  knee test error (kNN) median difference {np.median(t[a] - t[b]):+.4f}, "
             f"non-inferiority (1 point) p = {p_ni:.3g}\n  VERDICT: {'SUPPORTED' if ok else 'NOT SUPPORTED'}")


L.append("H1 (primary, AFFG): SuSA-MODE+AFFG more stable than SuSA-MODE, test error non-inferior")
gain_test(AFFG, CORE, "")
L.append("\nAFFG controls (descriptive): chosen design against its population and shuffled sources")
for c in ("-population", "-shuffled"):
    if AFFG + c in ALGS:
        gain_test(AFFG, AFFG + c, f"  vs {AFFG + c}")

L.append("\nH2 (accuracy): per-dataset Wilcoxon (30 paired seeds), Holm over the comparisons on each dataset")
for met in METRICS:
    t = PR[PR.metric == met]
    L.append(f"  {met}: SuSA-MODE W/T/L against")
    for a in [x for x in ALGS if x != CORE]:
        u = t[t.other == a].core_result.value_counts()
        L.append(f"    {a:42s} {u.get('win', 0):2d}/{u.get('tie', 0):2d}/{u.get('loss', 0):2d}")

L.append("\nFriedman mean ranks over datasets (rank 1 = best; dataset medians; stability = phi_mean)")
R = {}
for col, asc in (("med_test_HV", False), ("med_knee_test_err", True), ("med_knee_test_err_svm", True),
                 ("med_knee_test_err_rf", True), ("phi_mean", False)):
    if col not in S:
        continue
    M = P(col).dropna()
    R[col] = M.rank(axis=1, ascending=asc).mean()
    pf = friedmanchisquare(*[M[c] for c in M.columns]).pvalue if M.shape[1] > 2 and len(M) > 1 else np.nan
    L.append(f"  {col}: Friedman p = {pf:.3g}  (n datasets = {len(M)})")
L.append(pd.DataFrame(R).round(2).sort_values("med_test_HV").to_string())

L.append("\nH3 (stability against the baselines): dataset-level Wilcoxon on phi_mean, two-sided, Holm")
ph = P("phi_mean"); others = [a for a in ALGS if a != CORE]
ps = [wx(ph[CORE], ph[a]) for a in others]
for a, p, pa in zip(others, ps, holm(ps)):
    dlt = (ph[CORE] - ph[a]).dropna()
    L.append(f"  {a:42s} mean diff {dlt.mean():+.4f}, better/worse {int((dlt > 0).sum())}/{int((dlt < 0).sum())}, "
             f"p_holm = {pa:.3g}")

L.append("\nH4 (post-hoc voting): NSGA-II+vote against NSGA-II (stability one-sided; test error non-inferiority)")
pv, tv = P("vphi_mean"), P("med_vote_test_err")
for a in ("NSGA-II", CORE):
    g = (pv[a] - ph[a]).dropna()
    p_st = wx(pv[a], ph[a], "greater")
    p_ni = wx(P("med_knee_test_err")[a] + MARGIN, tv[a], "greater")
    tag = "H4" if a == "NSGA-II" else "exploratory"
    line = (f"  {a}+vote ({tag}): stability gain {g.mean():+.4f} (better/worse {int((g > 0).sum())}/"
            f"{int((g < 0).sum())}), p = {p_st:.3g}; test error non-inferiority p = {p_ni:.3g}")
    if tag == "H4":
        ok = p_st < ALPHA and g.mean() > 0 and p_ni < ALPHA
        line += f"; {'SUPPORTED' if ok else 'NOT SUPPORTED'}"
    L.append(line)

L.append("\nDiagnostics (medians over datasets of per-dataset medians)")
diag = [c for c in ("med_knee_size", "med_n_front", "med_eff_n_final", "med_acc_on", "med_acc_off", "med_wall_seconds") if c in S]
L.append(S.groupby("algorithm")[diag].median().round(3).to_string())
L.append("\nStability per dataset (phi_mean) is in fs2_main_summary.csv, with 95% CIs per matched size.")
txt = "\n".join(L); (RES / f"fs2_{GROUP}_verdicts.txt").write_text(txt + "\n"); print(txt)
