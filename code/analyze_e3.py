"""
E3 analysis (PREREGISTRATION_E3_E4.md): is survival the right success signal?
Reads results/e3_raw.csv, writes results/e3_tests.csv, results/e3_verdicts.txt.
"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from analyze_heldout import holm, a12

REF = "SuSA-MODE"
ALT = {"SuSA-MODE-PD": "parent dominance", "SuSA-MODE-PND": "parent non-dominance",
       "SuSA-MODE-ARC": "archive entry", "SuSA-MODE-TCHraw": "Tchebycheff, raw objectives",
       "SuSA-MODE-TCHnorm": "Tchebycheff, normalised objectives"}
OTHER = ["SuSA-MODE-THIN", "SuSA-MODE-FIX"]
CONF = [REF] + list(ALT) + OTHER
IND = {"HV": False, "IGDplus": True, "IGD": True}      # True = lower is better
PRIMARY = ["HV", "IGDplus"]
MARGIN = 0.01

d = pd.read_csv("results/e3_raw.csv")
d = d[d.status == "ok"].drop_duplicates(["problem", "algorithm", "seed"], keep="last")
probs = sorted(d.problem.unique())


def paired(A, B, ind, low):
    """Per problem: Wilcoxon B vs A; pooled relative differences with A better > 0."""
    rows, rel = [], []
    for p in probs:
        v = d[d.problem == p].pivot(index="seed", columns="algorithm", values=ind)
        if A not in v or B not in v:
            continue
        v = v[[A, B]].dropna()
        pv = 1.0 if np.allclose(v[A], v[B]) else wilcoxon(v[A], v[B]).pvalue
        diff = (v[B] - v[A]) if low else (v[A] - v[B])          # > 0: A better
        den = abs(v[B].mean()) or abs(v[A].mean()) or 1.0
        rel.append(diff / den)
        rows.append(dict(problem=p, A=A, B=B, indicator=ind, mean_A=v[A].mean(), mean_B=v[B].mean(),
                         p=pv, A_better=diff.mean() > 0,
                         A12=a12(v[B], v[A]) if low else a12(v[A], v[B])))
    return pd.DataFrame(rows), (pd.concat(rel) if rel else pd.Series(dtype=float))


tests, pooled = [], {}
for ind, low in IND.items():
    block = []
    for B in CONF[1:]:
        t, rel = paired(REF, B, ind, low); block.append(t); pooled[(ind, B)] = rel
    t = pd.concat(block); t["p_holm"] = holm(t.p)
    t["outcome"] = np.where(t.p_holm >= .05, "tie", np.where(t.A_better, "win", "loss"))
    tests.append(t)
for ind, low in IND.items():                      # mechanism test THIN vs PD, own Holm group
    t, rel = paired("SuSA-MODE-THIN", "SuSA-MODE-PD", ind, low); pooled[(ind, "THINvsPD")] = rel
    t["p_holm"] = holm(t.p)
    t["outcome"] = np.where(t.p_holm >= .05, "tie", np.where(t.A_better, "win", "loss"))
    tests.append(t)
T = pd.concat(tests); T.to_csv("results/e3_tests.csv", index=False)


def wtl(A, B, ind):
    s = T[(T.A == A) & (T.B == B) & (T.indicator == ind)].outcome
    return (s == "win").sum(), (s == "tie").sum(), (s == "loss").sum()


def p_ni(rel):        # A non-inferior: median(A - B) > -margin
    return wilcoxon(rel + MARGIN, alternative="greater").pvalue if len(rel) else 1.0


def p_sup(rel):       # A superior: median(A - B) > 0
    return wilcoxon(rel, alternative="greater", zero_method="zsplit").pvalue if len(rel) and np.any(rel != 0) else 1.0


def level(A, B, key):
    out = []
    for ind in PRIMARY:
        w, ti, l = wtl(A, B, ind); rel = pooled[(ind, key)]
        ni, sup = p_ni(rel) < .05 and l <= w, p_sup(rel) < .05 and w > l
        out.append((ind, w, ti, l, p_ni(rel), p_sup(rel), "superior" if sup and ni else "non-inferior" if ni else "not shown"))
    lv = [o[-1] for o in out]
    verdict = "superior" if all(x == "superior" for x in lv) else \
              "non-inferior" if all(x in ("superior", "non-inferior") for x in lv) else "not shown"
    return out, verdict


L = ["E3 PRE-REGISTERED RULES (PREREGISTRATION_E3_E4.md); primary indicators HV and IGD+, margin 1%\n"]
vs = {}
for B, label in ALT.items():
    out, v = level(REF, B, B); vs[B] = v
    for ind, w, ti, l, pn, ps, lev in out:
        L.append(f"[E3-1] survival vs {label:36s} {ind:8s} W/T/L {w}/{ti}/{l}  p_NI={pn:.2g}  p_sup={ps:.2g}  -> {lev}")
    L.append(f"   VERDICT survival vs {label}: {v.upper()}\n")
if all(v == "superior" for v in vs.values()):
    c1 = "C1 STRONG: survival is better than every tested alternative signal."
elif all(v in ("superior", "non-inferior") for v in vs.values()):
    c1 = "C1 HOLDS: survival is at least as good as every tested alternative (superior to: " + \
         ", ".join(ALT[b] for b, v in vs.items() if v == "superior") + ")."
else:
    c1 = "C1 WEAKENED: survival is not shown to be at least as good as: " + \
         ", ".join(ALT[b] for b, v in vs.items() if v == "not shown") + "."
L.append("C1 VERDICT: " + c1 + "\n")

out, v = level(REF, "SuSA-MODE-THIN", "SuSA-MODE-THIN")
for ind, w, ti, l, pn, ps, lev in out:
    L.append(f"[E3-2] survival vs survival thinned to the PD count  {ind:8s} W/T/L {w}/{ti}/{l}  p_sup={ps:.2g} -> {lev}")
out2, v2 = level("SuSA-MODE-THIN", "SuSA-MODE-PD", "THINvsPD")
for ind, w, ti, l, pn, ps, lev in out2:
    L.append(f"[E3-2] thinned survival vs parent dominance (same count) {ind:8s} W/T/L {w}/{ti}/{l}  p_sup={ps:.2g} -> {lev}")
count = v == "superior"; ident = v2 == "superior"
L.append("   INTERPRETATION (fixed in advance): " + (
    "both the number and the identity of the successes matter" if count and ident else
    "the advantage comes from the larger number of successes" if count else
    "the advantage comes from which offspring count as successes" if ident else
    "neither explanation is supported at this sample size") + "\n")

out, v = level(REF, "SuSA-MODE-FIX", "SuSA-MODE-FIX")
for ind, w, ti, l, pn, ps, lev in out:
    L.append(f"[E3-3] survival-adapted F/CR vs fixed F/CR  {ind:8s} W/T/L {w}/{ti}/{l}  p_sup={ps:.2g} -> {lev}")

L.append("\nSuccess density (mean share of DE offspring counted as successes per generation):")
dens = d.groupby("algorithm")[["succ_G", "surv_G", "pdom_G"]].mean().reindex(CONF)
L.append(dens.round(3).to_string())
L.append("\nAverage ranks over the 16 problems (lower is better) and Friedman test:")
for ind, low in IND.items():
    mean = d.groupby(["problem", "algorithm"])[ind].mean().unstack().reindex(columns=CONF)
    r = mean.rank(axis=1, ascending=low).mean()
    st = friedmanchisquare(*[mean[c] for c in CONF])
    L.append(f"  {ind:8s} " + "  ".join(f"{c.replace('SuSA-MODE', 'S')}:{r[c]:.2f}" for c in CONF) +
             f"   Friedman p = {st.pvalue:.2g}")
txt = "\n".join(L); open("results/e3_verdicts.txt", "w").write(txt + "\n"); print(txt)
