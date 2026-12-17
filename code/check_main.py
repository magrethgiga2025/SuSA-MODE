"""Quick check of every point 15 configuration before the main run (5 generations, 1 seed,
one small and one high-dimensional dataset). Writes to results_check/, not results/."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import multiprocessing as mp
import run_fs2

run_fs2.N_GEN_FS = 5
run_fs2.RES = Path(__file__).resolve().parent / "results_check"


def one(t):
    return run_fs2.run(t)


if __name__ == "__main__":
    tasks = [("main", ds, alg, 1) for ds in ("Wine", "colon") for alg in run_fs2.MAIN_CONFIGS]
    with mp.Pool(min(len(tasks), 24)) as p:
        rows = p.map(one, tasks)
    bad = 0
    for r in rows:
        ok = r["status"] == "ok" and r.get("n_evals") == 500
        bad += not ok
        print(f"{r['dataset']:6s} {r['algorithm']:46s} {r['status']:5s} evals={r.get('n_evals')} "
              f"front={r.get('n_front')} knee={r.get('knee_size')} test={r.get('knee_test_err', float('nan')):.3f} "
              f"svm={r.get('knee_test_err_svm', float('nan')):.3f} rf={r.get('knee_test_err_rf', float('nan')):.3f} "
              f"vote={r.get('vote_test_err', float('nan')):.3f} t={r['wall_seconds']}s {r['error']}")
    print("ALL OK" if bad == 0 else f"{bad} PROBLEM(S): status not ok or evaluations != 500")
