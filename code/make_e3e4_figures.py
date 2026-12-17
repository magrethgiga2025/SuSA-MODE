"""
Phase B figures (points 7, 8, 10) from the committed E3/E4 results.
  Fig_signals.pdf  E3: (a) success density against average HV rank, (b) W/T/L of survival against each alternative
  Fig_scale.pdf    E4: (a) share of runs identical to the unscaled run, (b) change in final IGD+ under rescaling
Usage: python make_e3e4_figures.py [results_dir] [outdir]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else RES / "figures"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY, LGREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2ac", "#dcdad4", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "pdf.fonttype": 42})
B = "SuSA-MODE"
SIG = {B: "Survival (SuSA-MODE)", B + "-PD": "Parent dominance", B + "-PND": "Parent non-domination",
       B + "-ARC": "Archive entry", B + "-TCHraw": "Tchebycheff, raw", B + "-TCHnorm": "Tchebycheff, normalised",
       B + "-THIN": "Thinned survival", B + "-FIX": "Fixed $F$, $CR$ (control)"}

# ---------------------------------------------------------------- E3
d = pd.read_csv(RES / "e3_raw.csv"); d = d[(d.exp == "e3") & (d.status == "ok")]
dens = d.groupby(["algorithm", "problem"]).succ_G.mean().groupby("algorithm").mean()    # problem-averaged
m = d.groupby(["problem", "algorithm"])[["HV", "IGDplus"]].mean()
rHV = m.HV.unstack().rank(axis=1, ascending=False).mean()
rIG = m.IGDplus.unstack().rank(axis=1).mean()
t = pd.read_csv(RES / "e3_tests.csv"); t = t[t.A == B]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.05, 1]})
off = {B: (8, 1), B + "-PD": (-4, -12), B + "-ARC": (8, -8), B + "-THIN": (-6, 7), B + "-FIX": (6, -3),
       B + "-PND": (-62, 5), B + "-TCHraw": (6, -9), B + "-TCHnorm": (6, 4)}
for a in SIG:
    c = BLUE if a == B else GREY
    a1.scatter(dens[a], rHV[a], s=34 if a == B else 24, color=c, edgecolor="white", linewidth=0.6, zorder=3)
    a1.annotate(SIG[a], (dens[a], rHV[a]), textcoords="offset points", xytext=off[a], fontsize=6.5,
                color=INK if a == B else MUTED, fontweight="bold" if a == B else "normal")
a1.set_xlabel("Success density (share of DE offspring counted as successes)", fontsize=7)
a1.set_ylabel("Average HV rank (lower is better)")
a1.set_xlim(0, 0.95); a1.set_ylim(2.3, 7.2)
a1.set_title("(a) Strict signals rank best", fontsize=8, loc="left")

alts = [B + s for s in ("-PD", "-ARC", "-THIN", "-FIX", "-TCHraw", "-TCHnorm", "-PND")]
y = np.arange(len(alts))[::-1]; h = 0.36
for k, (ind, dy) in enumerate((("HV", h / 2), ("IGDplus", -h / 2))):
    sub = t[t.indicator == ind].groupby("B").outcome.value_counts().unstack(fill_value=0).reindex(alts)
    w, ti, lo = sub.get("win", 0).values, sub.get("tie", 0).values, sub.get("loss", 0).values
    yy = y + dy
    a2.barh(yy, w, height=h, color=BLUE, edgecolor="white", linewidth=0.6, label="SuSA-MODE better" if k == 0 else None)
    a2.barh(yy, ti, left=w, height=h, color=LGREY, edgecolor="white", linewidth=0.6, label="No difference" if k == 0 else None)
    a2.barh(yy, lo, left=w + ti, height=h, color=ORANGE, edgecolor="white", linewidth=0.6, label="SuSA-MODE worse" if k == 0 else None)
    for yi in yy:
        a2.text(16.3, yi, "HV" if ind == "HV" else "IGD$^+$", va="center", fontsize=6, color=MUTED)
a2.set_yticks(y); a2.set_yticklabels([SIG[a] for a in alts], fontsize=6.8)
a2.set_xlim(0, 18.5); a2.set_xticks([0, 4, 8, 12, 16]); a2.set_xlabel("Number of problems (Holm-corrected Wilcoxon)")
a2.set_title("(b) Survival against each alternative", fontsize=8, loc="left")
a2.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3)
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "Fig_signals.pdf"); fig.savefig(OUT / "Fig_signals.png", dpi=200)

# ---------------------------------------------------------------- E4
s = pd.read_csv(RES / "e4_sensitivity.csv")
SC = {B: "SuSA-MODE", B + "-pymoo": "pymoo normaliser", B + "-PD": "Parent dominance",
      B + "-TCHnorm": "Tchebycheff, normalised", B + "-TCHraw": "Tchebycheff, raw", B + "-FIX": "Fixed $F$, $CR$"}
order = [B, B + "-FIX", B + "-PD", B + "-TCHnorm", B + "-pymoo", B + "-TCHraw"]
ident = s.assign(same=s.first_diff < 0).groupby(["algorithm", "scale"]).same.mean().unstack()

fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
y = np.arange(len(order))[::-1]; h = 0.36
for k, (sc, lab, col) in enumerate((("pow2", "Power-of-two factors", BLUE), ("gen", "General factors", ORANGE))):
    v = 100 * ident.loc[order, sc].values
    b1.barh(y + (h / 2 if k == 0 else -h / 2), v, height=h, color=col, edgecolor="white", linewidth=0.6, label=lab)
    for yi, vi in zip(y + (h / 2 if k == 0 else -h / 2), v):
        b1.text(vi + 1.5, yi, f"{vi:.0f}", va="center", fontsize=6, color=MUTED)
b1.set_yticks(y); b1.set_yticklabels([SC[a] for a in order], fontsize=6.8)
b1.get_yticklabels()[0].set_fontweight("bold")
b1.set_xlim(0, 115); b1.set_xticks([0, 25, 50, 75, 100])
b1.set_xlabel("Runs identical to the unscaled run (%)")
b1.set_title("(a) Exact invariance", fontsize=8, loc="left")
b1.legend(frameon=False, fontsize=6.3, loc="lower right")

g = s[s.scale == "gen"]
data = [100 * g[g.algorithm == a].dIGDp.values for a in order]
bp = b2.boxplot(data, positions=y, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color=INK, lw=1), whiskerprops=dict(color=MUTED, lw=0.6),
                capprops=dict(color=MUTED, lw=0.6))
for patch, a in zip(bp["boxes"], order):
    patch.set(facecolor=BLUE if a == B else LGREY, edgecolor=MUTED, linewidth=0.6)
rng = np.random.default_rng(0)
for yi, v in zip(y, data):
    b2.scatter(v, yi + rng.uniform(-0.17, 0.17, len(v)), s=2.5, color=MUTED, alpha=0.45, linewidths=0, zorder=3)
b2.set_yticks(y); b2.set_yticklabels([SC[a] for a in order], fontsize=6.8)
b2.get_yticklabels()[0].set_fontweight("bold")
b2.set_xlabel("Change in final IGD$^+$, general factors (%)")
b2.set_title("(b) Sensitivity of the final front", fontsize=8, loc="left")
for ax in (b1, b2):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "Fig_scale.pdf"); fig.savefig(OUT / "Fig_scale.png", dpi=200)

print("E3 HV ranks:", rHV.round(2).to_dict())
print("E3 density:", dens.round(3).to_dict())
print("E4 identical (%):"); print((100 * ident.loc[order]).round(1).to_string())
print("E4 median dIGD+ (%), general:", {a: round(float(np.median(v)), 2) for a, v in zip(order, data)})
print(f"wrote {OUT/'Fig_signals.pdf'} and {OUT/'Fig_scale.pdf'}")
