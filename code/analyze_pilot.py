"""
Point 14: choose the AFFG design on the pilot datasets (rule in PREREGISTRATION_PILOT.md).
Reads results/fs2_pilot.csv and the saved fronts; writes results/fs2_pilot_choice.txt.
"""
from pathlib import Path
import numpy as np, pandas as pd
from fs2_metrics import nogueira, matched_subset

RES = Path("results"); CORE = "SuSA-MODE"; SIZES = (5, 10, 20, 50)
d = pd.read_csv(RES / "fs2_pilot.csv"); d = d[d.status == "ok"].drop_duplicates(["dataset", "algorithm", "seed"], keep="last")


def stability(ds, alg):
    runs = []
    for f in sorted((RES / "fs2_pilot" / ds / alg).glob("s*.npz")):
        z = np.load(f); D = int(z["D"])
        runs.append((np.unpackbits(z["masks"], axis=1)[:, :D].astype(bool), z["F_train"], D))
    if len(runs) < 2:
        return {}
    D = runs[0][2]
    return {k: nogueira(np.array([matched_subset(m, F, k) for m, F, _ in runs]))
            for k in SIZES if k <= D / 2}


rows = []
for ds in sorted(d.dataset.unique()):
    for alg in sorted(d[d.dataset == ds].algorithm.unique()):
        st = stability(ds, alg); g = d[(d.dataset == ds) & (d.algorithm == alg)]
        rows.append(dict(dataset=ds, algorithm=alg, n=len(g), **{f"phi{k}": v for k, v in st.items()},
                         phi_mean=np.mean(list(st.values())) if st else np.nan,
                         med_test_err=g.knee_test_err.median(), med_test_HV=g.test_HV.median(),
                         med_knee_size=g.knee_size.median(), eff_n=g.eff_n_final.median()))
T = pd.DataFrame(rows); T.to_csv(RES / "fs2_pilot_summary.csv", index=False)
core = T[T.algorithm == CORE].set_index("dataset")
score, ok = {}, {}
for alg in T.algorithm.unique():
    if alg == CORE:
        continue
    g = T[T.algorithm == alg].set_index("dataset").reindex(core.index)
    score[alg] = float((g.phi_mean - core.phi_mean).mean())
    ok[alg] = bool((g.med_test_err <= core.med_test_err + 0.01).all())
S = pd.DataFrame({"stability_gain": score, "test_error_ok": ok}).sort_values("stability_gain", ascending=False)
L = ["POINT 14: AFFG DESIGN CHOICE (PREREGISTRATION_PILOT.md)\n",
     "Mean gain in Nogueira stability at matched sizes over the core, averaged over the pilot datasets;",
     "test_error_ok = median knee test error not worse than the core by more than 1 point on every pilot dataset.\n",
     S.head(15).round(4).to_string()]
eligible = S[S.test_error_ok]
if len(eligible):
    best = eligible.stability_gain.max()
    tied = eligible[eligible.stability_gain >= best - 1e-12].index
    def key(a):                                   # tie-break: smaller rho, then larger a_min
        p = a.split("-"); return (float(p[-2]), -float(p[-1]))
    choice = sorted(tied, key=key)[0]
    L.append(f"\nCHOSEN DESIGN: {choice}  (stability gain {best:+.4f})")
    if best <= 0:
        L.append("NOTE: no design improved stability on the pilot datasets; the choice goes to point 15 as is.")
else:
    L.append("\nNO DESIGN keeps the test error within 1 point of the core on every pilot dataset.")
L.append("\nPer-dataset values of the core and the chosen design are in results/fs2_pilot_summary.csv.")
txt = "\n".join(L); (RES / "fs2_pilot_choice.txt").write_text(txt + "\n"); print(txt)
