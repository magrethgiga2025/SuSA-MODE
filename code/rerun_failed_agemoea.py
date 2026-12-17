"""
Point 1 of the revision plan: rerun the 11 AGE-MOEA-II runs on ZDT2 that stopped
with ZeroDivisionError. Run from code/ after copying utils/agemoea_safe.py and the
patched algorithms/factory.py.

1. backs up results/raw_runs.csv,
2. removes only the failed rows (status != ok),
3. reruns them with run_experiments.py (finished runs are skipped).
"""
import shutil, subprocess, sys, time
import pandas as pd

RAW = "../results/raw_runs.csv"
import os
if not os.path.exists(RAW):
    RAW = "results/raw_runs.csv"
bak = RAW.replace(".csv", f"_before_agemoea_fix_{time.strftime('%Y%m%d_%H%M')}.csv")
shutil.copy(RAW, bak)
d = pd.read_csv(RAW)
bad = d.status != "ok"
print(f"backup: {bak}\nremoving {bad.sum()} failed rows:")
print(d[bad].groupby(["problem", "algorithm"]).size())
d[~bad].to_csv(RAW, index=False)
algs = sorted(d[bad].algorithm.unique())
if algs:
    subprocess.run([sys.executable, "-u", "run_experiments.py", "--n-jobs", "11",
                    "--algorithms", *algs], check=True)
d = pd.read_csv(RAW)
print("\nruns per algorithm on ZDT2 after the rerun:")
print(d[d.problem == "ZDT2"].groupby(["algorithm", "status"]).size())
