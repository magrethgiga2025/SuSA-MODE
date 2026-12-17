"""
E5 figures (replace Fig2 to Fig5 and Fig9 of the manuscript).
  python make_e5_figures.py [results_dir] [outdir]
Writes  Fig_cd.pdf      critical-difference diagrams, main group, HV and IGD+ (and many group if present)
        Fig2.pdf        IGD+ box plots on the six problems
        Fig4.pdf        W/T/L of SuSA-MODE against each baseline, HV and IGD+
        Fig5.pdf        convergence of IGD+ (median and interquartile band over 30 runs) on the six problems
        Fig9.pdf        sensitivity of IGD+ to H and N_A/N
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else RES / "figures"); OUT.mkdir(parents=True, exist_ok=True)
CORE = "SuSA-MODE"
SIX = ["DTLZ2", "DTLZ7", "WFG6", "WFG9", "MaF4", "LSMOP9"]
BLUE, ORANGE, AQUA, YELLOW, GREY, LGREY, INK, MUTED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                       "#b4b2ac", "#dcdad4", "#0b0b0b", "#52514e")
HILITE = {CORE: BLUE, "NSGA3-DE-SF": ORANGE, "SMS-EMOA": AQUA, "GDE3": YELLOW}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "pdf.fonttype": 42})


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)


def load(group):
    f = RES / f"e5_{group}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d[d.status == "ok"].drop_duplicates(["problem", "M", "algorithm", "seed"], keep="last")


# ---------------------------------------------------------------- CD diagrams
def cd_diagram(ax, ranks, cd, title):
    """Demsar-style diagram: average ranks on an axis, groups joined when their ranks differ by < CD."""
    r = ranks.sort_values(); k = len(r)
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, 1); ax.axis("off")
    ax.hlines(0.8, 1, k, color=MUTED, lw=0.7)
    for i in range(1, k + 1):
        ax.vlines(i, 0.8, 0.83, color=MUTED, lw=0.7); ax.text(i, 0.86, str(i), ha="center", fontsize=6.5, color=MUTED)
    ax.hlines(0.97, 1, 1 + cd, color=INK, lw=1.2); ax.text(1 + cd / 2, 0.99, f"CD = {cd:.2f}", ha="center", fontsize=6.5)
    half = int(np.ceil(k / 2))
    for j, (a, v) in enumerate(r.items()):
        left = j < half
        y = 0.68 - 0.085 * (j if left else k - 1 - j)
        xt = 0.6 if left else k + 0.4
        col = BLUE if a == CORE else MUTED
        ax.plot([v, v, xt], [0.8, y, y], color=col, lw=1.0 if a == CORE else 0.6)
        ax.text(xt + (-0.05 if left else 0.05), y, f"{a} ({v:.2f})", ha="right" if left else "left", va="center",
                fontsize=6.5, color=INK if a == CORE else MUTED, fontweight="bold" if a == CORE else "normal")
    # cliques: maximal runs of consecutive algorithms within CD
    vals = r.values; cl = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n, (i, j) in enumerate(cl):
        yy = 0.76 - 0.025 * n
        ax.hlines(yy, vals[i] - 0.05, vals[j] + 0.05, color=INK, lw=2.0)
    ax.set_title(title, fontsize=8, loc="left")


ranks = RES / "e5_main_ranks.csv"
if ranks.exists():
    R = pd.read_csv(ranks)
    Rm = pd.read_csv(RES / "e5_many_ranks.csv") if (RES / "e5_many_ranks.csv").exists() else None
    panels = [("main", "HV", R), ("main", "IGDplus", R)] + ([("many", "HV", Rm), ("many", "IGDplus", Rm)] if Rm is not None else [])
    fig, axs = plt.subplots(len(panels), 1, figsize=(7.2, 1.9 * len(panels)))
    axs = np.atleast_1d(axs)
    for ax, (g, ind, T), tag in zip(axs, panels, "abcd"):
        t = T[T.indicator == ind]
        lab = "HV" if ind == "HV" else "IGD$^+$"
        where = "16 benchmark problems" if g == "main" else "16 many-objective rows"
        cd_diagram(ax, t.set_index("algorithm")["rank"], float(t.cd.iloc[0]), f"({tag}) {lab}, {where}")
    fig.tight_layout(); fig.savefig(OUT / "Fig_cd.pdf"); fig.savefig(OUT / "Fig_cd.png", dpi=200); plt.close(fig)

d = load("main")
if d is not None:
    # ---------------------------------------------------------------- Fig2 box plots
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, p, tag in zip(axs.flat, SIX, "abcdef"):
        g = d[d.problem == p]
        order = g.groupby("algorithm").IGDplus.median().sort_values().index
        data = [g[g.algorithm == a].IGDplus.values for a in order]
        bp = ax.boxplot(data, orientation="vertical", widths=0.6, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=0.8), whiskerprops=dict(color=MUTED, lw=0.6),
                        capprops=dict(color=MUTED, lw=0.6), flierprops=dict(markersize=1.5, markeredgecolor=MUTED))
        for patch, a in zip(bp["boxes"], order):
            patch.set(facecolor=BLUE if a == CORE else LGREY, edgecolor=MUTED, linewidth=0.5)
        ax.set_yscale("log"); ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=60, ha="right", fontsize=5.6)
        for tl, a in zip(ax.get_xticklabels(), order):
            if a == CORE: tl.set_fontweight("bold"); tl.set_color(BLUE)
        ax.set_title(f"({tag}) {p}", fontsize=8, loc="left"); ax.set_ylabel("IGD$^+$" if tag in "ad" else ""); tidy(ax)
    fig.tight_layout(); fig.savefig(OUT / "Fig2.pdf"); fig.savefig(OUT / "Fig2.png", dpi=200); plt.close(fig)

    # ---------------------------------------------------------------- Fig4 W/T/L
    T = pd.read_csv(RES / "e5_main_tests.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
    others = list(T.other.unique())
    counts = {ind: T[T.indicator == ind].groupby("other").result.value_counts().unstack(fill_value=0)
                    .reindex(others).fillna(0) for ind in ("HV", "IGDplus")}
    # ONE order for both panels: they share the y-axis, so per-panel sorting mislabelled the HV bars
    order = sorted(others, key=lambda a: (counts["HV"].loc[a].get("win", 0), counts["IGDplus"].loc[a].get("win", 0)))
    for ax, ind, tag in zip(axs, ("HV", "IGDplus"), "ab"):
        c = counts[ind].reindex(order)
        y = np.arange(len(c))
        w, t_, l = (c.get(k, pd.Series(0, index=c.index)).values for k in ("win", "tie", "loss"))
        ax.barh(y, w, color=BLUE, edgecolor="white", lw=0.6, label="SuSA-MODE better")
        ax.barh(y, t_, left=w, color=LGREY, edgecolor="white", lw=0.6, label="No difference")
        ax.barh(y, l, left=w + t_, color=ORANGE, edgecolor="white", lw=0.6, label="SuSA-MODE worse")
        ax.set_yticks(y); ax.set_yticklabels(c.index, fontsize=6.8); ax.set_xlabel("Number of problems")
        ax.set_title(f"({tag}) {'HV' if ind == 'HV' else 'IGD$^+$'}", fontsize=8, loc="left"); tidy(ax)
    axs[0].legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(1.04, -0.18), ncol=3)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.27, top=0.9); fig.savefig(OUT / "Fig4.pdf"); fig.savefig(OUT / "Fig4.png", dpi=200); plt.close(fig)

    # ---------------------------------------------------------------- Fig5 convergence
    tdir = RES / "e5_trace" / "main"
    if tdir.exists():
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
        for ax, p, tag in zip(axs.flat, SIX, "abcdef"):
            for a in sorted(d.algorithm.unique(), key=lambda a: a in HILITE):
                files = sorted(tdir.glob(f"{p}_M3__{a.replace('/', '_')}__*.npz"))
                if not files:
                    continue
                runs = [np.load(f) for f in files]
                n = min(len(r["IGDplus"]) for r in runs)
                Y = np.array([r["IGDplus"][:n] for r in runs]); x = runs[0]["n_eval"][:n]
                med, q1, q3 = np.median(Y, 0), np.percentile(Y, 25, 0), np.percentile(Y, 75, 0)
                col = HILITE.get(a, GREY)
                ax.plot(x, med, color=col, lw=1.4 if a == CORE else (1.0 if a in HILITE else 0.6),
                        label=a if a in HILITE else None, zorder=3 if a in HILITE else 1)
                if a in HILITE:
                    ax.fill_between(x, q1, q3, color=col, alpha=0.15, lw=0)
            ax.set_yscale("log"); ax.set_title(f"({tag}) {p}", fontsize=8, loc="left")
            ax.set_xlabel("Evaluations" if tag in "def" else ""); ax.set_ylabel("IGD$^+$" if tag in "ad" else ""); tidy(ax)
        h, lab = axs.flat[0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=GREY, lw=0.6)); lab.append("Other algorithms")
        fig.legend(h, lab, frameon=False, fontsize=6.5, loc="lower center", ncol=5)
        fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "Fig5.pdf"); fig.savefig(OUT / "Fig5.png", dpi=200); plt.close(fig)

s = RES / "e5_sens_summary.csv"
if s.exists():
    S = pd.read_csv(s)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8), layout="constrained")
    lim = np.nanpercentile(np.abs(S["rel_change_%"]), 95) or 1.0
    for ax, p, tag in zip(axs.flat, SIX, "abcdef"):
        m = S[S.problem == p].pivot(index="H", columns="A", values="rel_change_%")
        im = ax.imshow(m.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns); ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m.values[i, j]:+.0f}", ha="center", va="center", fontsize=6, color=INK)
        ax.set_title(f"({tag}) {p}", fontsize=8, loc="left")
        ax.set_xlabel("$N_\\mathcal{A}/N$" if tag in "def" else ""); ax.set_ylabel("$H$" if tag in "ad" else "")
    cb = fig.colorbar(im, ax=axs, shrink=0.7, label="Change in median IGD$^+$ vs default (%)")
    fig.savefig(OUT / "Fig9.pdf"); fig.savefig(OUT / "Fig9.png", dpi=200); plt.close(fig)
print("figures in", OUT)
