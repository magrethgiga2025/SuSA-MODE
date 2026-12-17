"""Rescore IGD and IGD+ of the 3-objective many-group rows against the main-set fronts.

run_e5.py scored the many group with cached fronts from results/e5_fronts/. For M = 3 these differ
from the corrected fixed fronts of the main set for WFG4 (136 vs 5,050 points) and MaF4 (1,035 vs
2,016 points); DTLZ2 and DTLZ7 are identical. HV and HVn depend only on the front's ideal and nadir
points, which agree, so only IGD and IGD+ change. The saved final fronts (results/e5_F/many/) are
rescored; nothing is rerun. Run from the code/ folder:  python rescore_many_m3.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus

RES = Path(__file__).resolve().parent / "results"
csv = RES / "e5_many.csv"
d = pd.read_csv(csv)
backup = RES / "e5_many_before_m3_rescore.csv"
if not backup.exists():
    d.to_csv(backup, index=False)
safe = lambda s: s.replace("/", "_")
n = 0
for name in ("WFG4", "MaF4", "DTLZ2", "DTLZ7"):
    pf = np.load(RES / "fronts" / f"{name}.npy")
    for i in d.index[(d.M == 3) & (d.problem == name) & (d.status == "ok")]:
        r = d.loc[i]
        F = np.load(RES / "e5_F" / "many" / f"{name}_M3__{safe(r.algorithm)}__{int(r.seed)}.npy")
        d.at[i, "IGD"], d.at[i, "IGDplus"] = float(IGD(pf)(F)), float(IGDPlus(pf)(F))
        n += 1
d.to_csv(csv, index=False)
print(f"rescored {n} rows; original kept as {backup.name}")
