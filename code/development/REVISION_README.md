# Revision additions

Two additions to the reproducibility package:

1. **Two new baselines**, SMS-EMOA and GDE3, for the 16-problem study and the many-objective study.
2. **A real-world application**, bi-objective feature selection, run with KOA and all eight baselines.

Nothing in KOA (`algorithms/koa_final_v3.py`) or in the six original baselines was changed.

## Changed / new files

| File | Change |
|---|---|
| `code/algorithms/factory.py` | new `SMS-EMOA` (pymoo; same SBX/PM operators and shared initial population as NSGA-II/III) and `GDE3` (pymoode; DE/rand/1/bin, F = CR = 0.5) |
| `code/config.py` | `ALGORITHMS` now lists 9 algorithms |
| `code/run_experiments.py`, `code/run_many_objective.py` | new `--algorithms` option |
| `code/run_runtime.py`, `code/make_plots.py` | include the new algorithms |
| `code/analyze_many_objective.py` | **new**: Holm–Wilcoxon tests and the LaTeX many-objective table |
| `code/fs_problem.py`, `code/run_feature_selection.py`, `code/analyze_feature_selection.py` | **new**: feature-selection application |
| `requirements.txt` | adds `pymoode`, `scikit-learn`, `joblib` |

## Step 0 – install and restore the existing results

```bash
pip install -r requirements.txt
cd code
mkdir -p results
cp ../results/raw_runs.csv ../results/many_objective_raw.csv results/
```

The runners resume from `code/results/`, so the copy is needed. Without it they would
rerun KOA and all six existing baselines.

## Step 1 – run only the new baselines (16-problem study)

```bash
python run_experiments.py --algorithms SMS-EMOA GDE3 --n-jobs 16
python analyze_results.py
```

Existing rows in `raw_runs.csv` are skipped. `analyze_results.py` then recomputes all
Wilcoxon tests, the Holm correction and the Friedman ranks over the 9 algorithms. Some
W/T/L counts for the old baselines can change, because the Holm family is now larger.

## Step 2 – many-objective study

```bash
python run_many_objective.py --algorithms GDE3 --n-jobs 16
python run_many_objective.py --algorithms SMS-EMOA --m-values 3 5 --n-jobs 16
python analyze_many_objective.py
```

SMS-EMOA needs exact hypervolume contributions in every generation, which becomes very
slow at M = 8 and 10. Time one run first:

```bash
python run_many_objective.py --algorithms SMS-EMOA --m-values 8 --n-runs 1 --problems DTLZ2
```

If one run takes hours, report SMS-EMOA for M = 3, 5 only (the table shows "--" for
M = 8, 10) and say so in the paper.

The caption's comparison count updates automatically (96 → 128 with 8 baselines).

## Step 3 – feature-selection application

Built-in datasets: Wine, WDBC, Digits. Download the other five with
`pip install ucimlrepo` and `python download_fs_datasets.py`, or manually from the UCI Machine Learning
Repository and save them as `code/data_fs/<Name>.csv` (numeric features, class label in
the last column):

* Ionosphere
* Sonar
* HillValley
* Musk1
* Arrhythmia

```bash
python run_feature_selection.py --algorithms KOA NSGA-II --runs 2 --datasets Wine   # quick check
python run_feature_selection.py --n-jobs 16                                         # full study
python analyze_feature_selection.py
```

Setup (state this in the paper):

* **Objectives:** f1 = fraction of features selected; f2 = 5-fold inner-CV error of k-NN (k = 5)
  on the training split.
* **Encoding:** x ∈ [0,1]^D, feature j selected iff x_j > 0.5.
* **Splits:** stratified 70/30 split per run; seed k fixes the split of run k for every
  algorithm.
* **Budget:** population 100, 100 generations, 30 runs, shared LHS initial population.
* **Indicators:**
  * HV of the training front, reference point (1.1, 1.1).
  * IGD w.r.t. the non-dominated union of all final fronts per dataset (no true front exists).
  * HV of the same solutions on the test split.

Output: `results/feature_selection_tables/fs_tables.tex`. It contains the training-HV, IGD
and test-HV tables, a W/T/L + Friedman table and a dataset table, plus the per-run CSVs.
