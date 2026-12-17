"""ERRATUM_FRONTS.md, main benchmark: rerun every algorithm on WFG1, WFG4, WFG6 and WFG9
with the fixed fronts. WFG9's pymoo front is deterministic, but it is rerun too so that all
WFG problems are scored the same way. All other rows of raw_runs.csv are kept unchanged."""
import shutil, subprocess, sys, time
import pandas as pd
from run_experiments import RAW_CSV

WFG = ["WFG1", "WFG4", "WFG6", "WFG9"]
d = pd.read_csv(RAW_CSV)
old = RAW_CSV.with_name("raw_runs_v1_random_fronts.csv")
if not old.exists():
    shutil.copy(RAW_CSV, old)
    print("original kept as", old)
d[~d.problem.isin(WFG)].to_csv(RAW_CSV, index=False)
print(f"removed {d.problem.isin(WFG).sum()} WFG rows; rerunning them")
n_jobs = sys.argv[1] if len(sys.argv) > 1 else "60"
subprocess.run([sys.executable, "-u", "run_experiments.py", "--n-jobs", n_jobs,
                "--problems", *WFG], check=True)
d = pd.read_csv(RAW_CSV)
print(d[d.problem.isin(WFG)].groupby(["problem", "status"]).size())
