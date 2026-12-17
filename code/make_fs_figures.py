"""
Point 15 figures from results/fs2_main_summary.csv (commit 60340a4).
  Fig6.pdf  Friedman mean ranks of the 11 configurations over the 21 datasets on six outcomes
  Fig7.pdf  (a) stability against the number of features, (b) effect of post-hoc voting
Usage: python make_fs_figures.py [path/to/fs2_main_summary.csv] [outdir]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "results/fs2_main_summary.csv")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "."); OUT.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(SRC)
A = "SuSA-MODE+AFFG-filter-band-0.2-0.1"
LABEL = {"SuSA-MODE": "SuSA-MODE", A: "SuSA-MODE+AFFG", A + "-population": "AFFG (population)",
         A + "-shuffled": "AFFG (shuffled)", "SuSA-MODE-DEonly": "SuSA-MODE-DEonly",
         "SuSA-MODE-SBXonly": "SuSA-MODE-SBXonly", "NSGA-II": "NSGA-II", "GDE3": "GDE3",
         "SMS-EMOA": "SMS-EMOA", "SparseEA": "SparseEA", "SparseEA-SI": "SparseEA-SI"}
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2ac", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "pdf.fonttype": 42})

P = lambda c: S.pivot(index="dataset", columns="algorithm", values=c)
N, K = S.dataset.nunique(), S.algorithm.nunique()
Q05 = {11: 3.219}                                         # Studentized range / sqrt(2), Demsar (2006)
CD = Q05[K] * np.sqrt(K * (K + 1) / (6 * N))

# ---------------- Fig6: Friedman mean ranks
panels = [("med_test_HV", False, "Test HV"), ("med_knee_test_err", True, "Test error, 5-NN"),
          ("med_knee_test_err_svm", True, "Test error, SVM"),
          ("med_knee_test_err_rf", True, "Test error, RF"),
          ("phi_mean", False, "Stability $\\hat\\Phi$"), ("vphi_mean", False, "Stability, voted")]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
for ax, (col, asc, title), tag in zip(axs.flat, panels, "abcdef"):
    r = P(col).rank(axis=1, ascending=asc).mean().sort_values()
    y = np.arange(len(r))[::-1]
    ax.barh(y, r.values, height=0.62, color=[BLUE if a == "SuSA-MODE" else GREY for a in r.index],
            edgecolor="white", linewidth=0.8)
    for yi, v in zip(y, r.values):
        ax.text(v + 0.12, yi, f"{v:.2f}", va="center", fontsize=6.5, color=MUTED)
    lim = r["SuSA-MODE"] + CD
    ax.axvline(lim, ls="--", lw=0.7, color=MUTED, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([LABEL[a] for a in r.index], fontsize=6.8)
    for t, a in zip(ax.get_yticklabels(), r.index):
        if a == "SuSA-MODE": t.set_fontweight("bold"); t.set_color(INK)
    ax.set_xlim(0, K + 1.5); ax.set_xlabel("Average rank", fontsize=7)
    ax.set_title(f"({tag}) {title}", fontsize=8, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
fig.tight_layout(w_pad=1.2, h_pad=1.4)
fig.savefig(OUT / "Fig6.pdf"); fig.savefig(OUT / "Fig6.png", dpi=200)

# ---------------- Fig7
ph, vph = P("phi_mean"), P("vphi_mean")
D = S.groupby("dataset").D.first()
order = D.sort_values().index
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
x = D[order].values
a1.vlines(x, ph.loc[order].min(axis=1), ph.loc[order].max(axis=1), color=GREY, lw=2.2, label="Range over the 11 configurations")
a1.scatter(x, ph.loc[order, "SuSA-MODE"], s=22, color=BLUE, zorder=3, edgecolor="white", linewidth=0.6,
           label="SuSA-MODE")
a1.set_xscale("log"); a1.set_xlabel("Number of features $D$ (log scale)"); a1.set_ylabel("Stability $\\hat\\Phi$ (mean over matched sizes)")
a1.axhline(0, lw=0.5, color=MUTED)
for ds in ("Wine", "Digits", "Madelon", "colon", "SMK_CAN_187"):
    a1.annotate(ds, (D[ds], ph.loc[ds].max()), textcoords="offset points",
                xytext=(-26, 2) if ds == "Digits" else (3, 3), fontsize=6.3, color=MUTED)
a1.set_title("(a) Stability falls with the number of features", fontsize=8, loc="left")
a1.legend(frameon=False, fontsize=6.5, loc="upper right"); a1.set_ylim(-0.03, 0.75)

ke, ve = P("med_knee_test_err"), P("med_vote_test_err")
for alg, colr, dx in (("NSGA-II", ORANGE, 0), ("SuSA-MODE", BLUE, 0)):
    for ds in order:
        a2.annotate("", xy=(ve.loc[ds, alg], vph.loc[ds, alg]), xytext=(ke.loc[ds, alg], ph.loc[ds, alg]),
                    arrowprops=dict(arrowstyle="-|>", color=colr, lw=0.8, alpha=0.85, mutation_scale=6))
    a2.scatter(ke[alg], ph[alg], s=10, color=colr, zorder=3, edgecolor="white", linewidth=0.4)
    a2.plot([], [], color=colr, lw=1.2, label=f"{alg}: knee subset $\\rightarrow$ voted subset")
a2.set_xlabel("Median knee test error (5-NN)"); a2.set_ylabel("Stability $\\hat\\Phi$")
a2.set_title("(b) Post-hoc voting raises stability", fontsize=8, loc="left")
a2.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1); a2.set_ylim(-0.03, 0.82)
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
fig.tight_layout(w_pad=2)
fig.savefig(OUT / "Fig7.pdf"); fig.savefig(OUT / "Fig7.png", dpi=200)
print(f"CD = {CD:.2f}; wrote {OUT/'Fig6.pdf'} and {OUT/'Fig7.pdf'}")
