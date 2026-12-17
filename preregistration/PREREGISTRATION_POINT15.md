# Pre-registration: main feature-selection study (revision point 15, experiments E6-E8)

Written after the pilot (point 14, commit b76937e) and before any point 15 run. The pilot datasets
(Dermatology, LSVT, lymphoma, nci9) are not used here.

## Status of AFFG after the pilot
The pre-registered choice rule selected `SuSA-MODE+AFFG-filter-band-0.2-0.1`. No pilot design
improved stability over the core (largest gain +0.0031, ineligible; chosen design -0.0099), and
13 of the 15 best-ranked designs worsened the knee test error by more than 1 point on at least one
pilot dataset. As pre-registered, the chosen design is tested here unchanged. The manuscript will
report AFFG as a pre-registered negative result if H1 is not supported, and AFFG is removed from the
title and the contribution list whatever the outcome; no AFFG redesign is made after the pilot.

## Protocol (point 12, unchanged; fs2_problem.py)
Stratified 70/30 outer split and stratified 5-fold inner folds fixed by the seed and shared by all
algorithms; mean imputation and min-max scaling fitted on each inner training fold only; after the
run, preprocessing refitted on the whole outer training set and final subsets scored on the
untouched test set. f1 = |S|/D, f2 = inner-CV 5-NN error. 10,000 counted classifier evaluations per
run (N = 100, 100 generations, initial population included), 30 seeds (paired across algorithms).

## Datasets (21)
Current (13): Wine, Vehicle, WDBC, Ionosphere, SPECTF, Sonar, Digits, Libras, HillValley, Musk1,
Semeion, Arrhythmia, Madelon. High-dimensional (8, scikit-feature): colon, ALLAML, GLIOMA,
Prostate_GE, lung, SMK_CAN_187, TOX_171, CLL_SUB_111.

## Configurations (11)
| Name | Role |
|---|---|
| SuSA-MODE | frozen core (tag susa-mode-frozen-v1) |
| SuSA-MODE+AFFG-filter-band-0.2-0.1 | pilot choice (H1) |
| ... -population, ... -shuffled | AFFG controls: frequencies from the population; archive frequencies on a fixed random feature permutation |
| SuSA-MODE-DEonly, SuSA-MODE-SBXonly | operator controls (AFFG acts on DE offspring only) |
| NSGA-II, GDE3, SMS-EMOA | general MOEA baselines (pymoo / pymoode, as in the benchmark) |
| SparseEA | Tian et al. (2019), Python port of PlatEMO, own initialisation; the D single-feature evaluations that give its feature scores are not counted in the budget (favours SparseEA) |
| SparseEA-SI | SparseEA operators and scores with the shared sparse initial population |

All except SparseEA start from the same sparse initial population per seed. Post-hoc voting is
applied to every run (size-corrected feature frequency over the final front, top-k features);
NSGA-II+vote is the pre-registered voting baseline, the others are exploratory.

## Outcomes
* Stability: Nogueira's estimator over the 30 runs at matched sizes k in {5, 10, 20, 50}, k <= D/2
  (subset on each run's final front closest to k, ties by lower training error), with 95% CIs;
  phi_mean = mean over the admissible sizes. For +vote: the top-k voted features of each run.
* Accuracy: test HV of the (|S|/D, test error) front, reference (1.1, 1.1); knee test error with
  5-NN, linear SVM and random forest (200 trees); knee = farthest point from the line joining the
  ends of the normalised training front.
* Diagnostics: knee size, front size, evaluations, AFFG effective support and acceptance rates, time.

## Hypotheses and decision rules (alpha = 0.05)
* **H1 (primary).** SuSA-MODE+AFFG is more stable than SuSA-MODE: one-sided Wilcoxon over the 21
  dataset-level phi_mean pairs with a positive mean gain, AND its median knee test error (5-NN) is
  non-inferior with a 1-point margin (one-sided Wilcoxon over datasets). Both needed.
* **H2 (accuracy, SuSA-MODE against each other configuration).** Per dataset, two-sided Wilcoxon over
  the 30 paired seeds on test HV and on knee test error (5-NN, SVM, RF), Holm-corrected over the 10
  comparisons on that dataset; reported as W/T/L. Friedman mean ranks over the 21 datasets.
  The claim "SuSA-MODE is a competitive wrapper feature-selection optimiser" is made only if, on test
  HV and on 5-NN knee test error, it has at least as many wins as losses against every general MOEA
  baseline and against SparseEA.
* **H3 (stability against the baselines).** Two-sided Wilcoxon over the 21 dataset-level phi_mean
  pairs, Holm over the 10 comparisons; reported whatever the direction.
* **H4 (voting).** NSGA-II+vote more stable than NSGA-II (one-sided, positive mean) with non-inferior
  knee-size test error (1-point margin); both needed.

Analysis: `analyze_fs2.py` (committed with this file); outputs fs2_main_summary.csv,
fs2_main_pairs.csv, fs2_main_verdicts.txt. Runs that fail are rerun with the same seed; if a
configuration still fails on a dataset, the dataset is reported with that configuration missing.
