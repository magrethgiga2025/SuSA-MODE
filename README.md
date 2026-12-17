# SuSA-MODE: reproducibility package

Code, pre-registrations and results for the paper

> M. D. Giga, Vinod Chandra S.S., F. Ojija, K. Gaurav. *SuSA-MODE: Learning operator and parameter control from a scale-invariant survival signal in multi-objective differential evolution.* (under review)

SuSA-MODE (Survival-based Success Adaptation for Multi-Objective Differential Evolution) learns, online, the share between archive-guided DE and SBX and the DE parameters (F, CR) from one credit signal: whether an offspring survives reference-direction selection. Range scaling inside that selection makes every run invariant to positive rescaling of the objectives.

## Repository layout

```
code/                 all scripts; run everything from this folder
  algorithms/         SuSA-MODE (koa2.py), the factory that builds every algorithm, and Python ports of baselines
  problems/           LSMOP, MaF and extra MaF problems
  utils/              metrics, fixed reference fronts, scaled problems, AFFG, scale-free normaliser, RNG guard
  development/        scripts from earlier development stages (not needed for the paper's results)
  results -> ../results   (symbolic link, so the scripts find their outputs)
results/              deposited outputs of the five experiments (CSV, LaTeX tables, verdict files)
  fronts/             fixed reference fronts used by every run (see preregistration/ERRATUM_FRONTS.md)
  logs/               console output of the pre-run checks and verdict scripts
preregistration/      decision rules, committed before each experiment was run
```

**Naming.** In the code, SuSA-MODE is built by `algorithms/koa2.py`, and older internal labels such as `KOA-II` and `KOA-S` (core) still appear in some scripts and file names. Experiment labels in file names map to the paper as follows:

| Paper | Code label | Pre-registration |
|---|---|---|
| Experiment 1: credit signals (Table 7, Fig. signals) | E3 | `PREREGISTRATION_E3_E4.md` |
| Experiment 2: objective rescaling (Sec. 5.2, Fig. scale) | E4 | `PREREGISTRATION_E3_E4.md` |
| Experiment 3: component study, held-out problems (Table 8) | E2 / heldout, P4 | `PREREGISTRATION_E2*.md`, `PREREGISTRATION_P4*.md`, `ERRATUM_FRONTS.md` |
| Experiment 4: benchmark against 15 algorithms (Table 9, Figs. 2–5, Tables S1–S14) | E5 | `PREREGISTRATION_E5*.md` |
| Experiment 5: wrapper feature selection, 21 datasets (Table 10, Figs. 6–7, Tables S15–S17) | fs2 (pilot, main) | `PREREGISTRATION_PILOT.md`, `PREREGISTRATION_POINT15.md` |

`FROZEN_CORE.md` records the frozen algorithm core used from Experiment 1 onward.

## Installation

Tested on Linux with Python 3.12 (the version used for the paper).

```bash
git clone https://github.com/magrethgiga2025/SuSA-MODE.git
cd SuSA-MODE
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
```

`pymoo` must be version 0.6.1.6: other versions change random streams and some operators.

## Reproducing the tables and figures from the deposited results (minutes)

These commands rebuild the statistics, tables and figures from the raw CSV files in `results/`, without re-running any optimiser.

```bash
cd code
python analyze_e3.py                     # Exp. 1 -> results/e3_tests.csv, e3_verdicts.txt
python make_e3e4_figures.py              # Exp. 1-2 figures -> results/figures/Fig_signals.pdf, Fig_scale.pdf
python analyze_heldout.py                # Exp. 3 -> heldout_tests.csv, heldout_ranks.csv, heldout_verdicts.txt
python analyze_e2b.py                    # Exp. 3, two-way component comparison
python analyze_normaliser.py             # Exp. 3, scale-free normaliser check
python analyze_e5.py                     # Exp. 4 -> e5_*_tests.csv, e5_*_ranks.csv, e5_*.tex, e5_verdicts.txt
python make_e5_figures.py results results/figures
python analyze_fs2.py                    # Exp. 5 -> fs2_main_summary.csv, fs2_main_pairs.csv, verdicts
python make_fs_figures.py results/fs2_main_summary.csv results/figures
python make_supplement_tables.py results results results supplement   # Tables S1-S17
```

We checked that `analyze_e3.py`, `analyze_heldout.py`, `analyze_e5.py` and `analyze_fs2.py` regenerate the deposited test, rank and LaTeX files byte for byte. The one exception is the selection-stability column (φ) of `fs2_main_summary.csv`, which needs the per-run feature masks in `results/fs2_main/` (see *Large files* below).

## Re-running the experiments (hours to days)

All runners are restartable: they skip runs already present in their output CSV. `--n-jobs` sets the number of worker processes. Seeds are 1–30 unless stated.

**Experiment 1 and 2 (credit signals, rescaling)**

```bash
python selftest_e3e4.py                  # must end with SELFTEST PASSED
python -u run_e3e4.py e3 --n-jobs 60     # -> results/e3_raw.csv
python -u run_e3e4.py e4 --n-jobs 60     # -> results/e4_raw.csv, results/e4_trace/
python analyze_e3.py; python analyze_e4.py
python verify_scale_invariance.py 100    # Proposition 4: identical runs under rescaled objectives
```

**Experiment 3 (components on held-out problems)**

```bash
python check_fronts.py; python validate_wfg_fronts.py; python check_heldout_problems.py
python -u run_heldout.py --n-jobs 60 --algorithms KOA-II KOA-S KOA-S-ArchG-PopR2 KOA-S-PopG-ArchR2 \
    KOA-S-NoArchive KOA-S-DEonly KOA-S-SBXonly KOA-S-NoAdapt KOA-II-PopGuide KOA-II-PopGuide-SF NSGA3-DE NSGA3-DE-SF
python analyze_heldout.py; python analyze_e2b.py; python analyze_normaliser.py
```

**Experiment 4 (benchmark, 16 algorithms)**

```bash
python check_e5.py
python -u run_e5.py main    --n-jobs 60
python -u run_e5.py many    --n-jobs 60
python -u run_e5.py dtlz6   --n-jobs 60
python -u run_e5.py sens    --n-jobs 60
python -u run_e5.py runtime --n-jobs 6
python rescore_many_m3.py                # see note below
python analyze_e5.py
python make_e5_figures.py results results/figures
```

**Experiment 5 (feature selection)**

```bash
python download_fs_data.py               # fetches the 21 public datasets (UCI / OpenML)
python check_fs2.py; python check_main.py
python -u run_fs2.py pilot --n-jobs 60; python analyze_pilot.py
python -u run_fs2.py main  --n-jobs 60; python analyze_fs2.py
python make_fs_figures.py results/fs2_main_summary.csv results/figures
```

`results/fs_datasets_table.csv` lists the datasets, their sizes and sources.

## Notes on corrections made before submission

- **Reference fronts.** pymoo samples some WFG fronts at random on each call. Every run uses one fixed front per problem, stored in `results/fronts/` (`utils/fixed_fronts.py`, `preregistration/ERRATUM_FRONTS.md`).
- **Many-objective set, M = 3.** `run_e5.py many` originally scored the three-objective instances against sparser cached fronts. `rescore_many_m3.py` rescores IGD and IGD+ of those instances from the saved final fronts (HV is unaffected). The deposited `results/e5_many*.csv`, `.tex` and `e5_verdicts.txt` are already rescored; `run_e5.py` now uses the fixed fronts directly for M = 3.
- **GDE3 and CMOPSO seeding.** pymoode's GDE3 draws from NumPy's global generator, and pymoo's CMOPSO survival step creates an unseeded generator, so these two did not repeat exactly under the same seed. `run_e5.py` now wraps them in `utils/deterministic_rng.py`, which makes them repeat exactly. Their deposited results were produced before this fix; for M = 3 in the many-objective set they come from separate runs of the main set (stated in Sec. 4.3 of the paper).
- **AGE-MOEA-II.** `utils/agemoea_safe.py` guards a division by zero in pymoo 0.6.1.6 that stopped 11 ZDT2 runs; runs that never hit it are bit-identical.
- `results/e3_raw.csv` contains 1,980 repeated (problem, algorithm, seed) rows from a restarted run. Their results, including the final-population hash, are identical and only `wall_seconds` differs; `analyze_e3.py` keeps the last row of each, so they do not affect any result.

## Development scripts

`code/development/` keeps the scripts from the stages before the pre-registered experiments, so the full history of the method is available: the first KOA versions and ablations (`run_ablation_final.py`, `run_factorial_ablation.py`), the earlier 16-problem and many-objective runs (`run_experiments.py`, `run_many_objective.py`), the first feature-selection study (`run_feature_selection.py`, `fs_problem.py`), parameter-sensitivity and convergence runs, and diagnostics. `REVISION_README.md` there describes that earlier stage. Earlier algorithm versions they use (`koa_ablation_final.py`, `koa2_frozen_v1.py`, `koa2_before_affg.py`, `factory_frozen_v1.py`, `factory_before_affg.py`) are in `code/algorithms/`.

None of these scripts is needed to reproduce the paper. To run one, stay in `code/` so that it finds the packages:

```bash
cd code
PYTHONPATH=.:development python development/run_experiments.py --help
```

`results/logs/` holds the console output of the checks run before each experiment (fronts, repeatability, problem definitions) and of the verdict scripts.

## Large files not in the repository

These outputs are not needed to rebuild the tables and figures, except where noted. They are archived separately: [archive DOI].

| Folder | Content | Needed for |
|---|---|---|
| `results/e4_raw.csv`, `results/e4_trace/` | Exp. 2 raw runs and adaptation traces | re-running `analyze_e4.py` (its output `e4_sensitivity.csv` is deposited) |
| `results/e3_F/`, `results/e4_X/` | final fronts and decision vectors of Exp. 1–2 | inspection only |
| `results/e5_F/` | final fronts of Exp. 4 | `rescore_many_m3.py` |
| `results/fs2_main/` | per-run feature masks of Exp. 5 | the stability column φ in `fs2_main_summary.csv` |

## Baselines

pymoo 0.6.1.6 provides NSGA-II, NSGA-III, MOEA/D, RVEA, AGE-MOEA-II, CMOPSO and SMS-EMOA; pymoode provides GDE3. AR-MOEA, PREA, LMPFE, RVEA-iGNG, MOEA/D-DE, NSGA3-DE and SparseEA are Python ports (`code/algorithms/`) written from the PlatEMO MATLAB implementations (Tian et al., IEEE CIM 12(4), 2017). PlatEMO source code is not redistributed here.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
