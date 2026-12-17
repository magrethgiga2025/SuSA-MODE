# Pre-registration: AFFG design choice on pilot datasets (revision point 14)

Written before any pilot run. The pilot datasets are used only here, never in point 15.

## Protocol (point 12, leak-free; fs2_problem.py)
Stratified 70/30 outer split and stratified 5-fold inner folds fixed by the seed; mean imputation
and min-max scaling fitted on each inner training fold only; after the run, preprocessing refitted
on the whole outer training set and final subsets scored on the untouched test set with 5-NN.
f1 = |S|/D, f2 = inner-CV 5-NN error. Decoding x_j > 0.5, at least one feature. Sparse start: each
individual selects 1 to s_max random features, s_max = min(300, max(ceil(0.1 D), min(D, 5))).
N = 100, 100 generations = 10,000 classifier evaluations per run, 30 seeds.

## Pilot datasets
Dermatology (OpenML 35), LSVT (OpenML 1484), lymphoma and nci9 (scikit-feature); the last two are
high-dimensional. Sizes as printed by download_fs_data.py.

## Configurations (37)
SuSA-MODE (core) and SuSA-MODE+AFFG with
* filtered flips, frequency version sc (size-corrected), raw or band, rho in {0.05, 0.1, 0.2},
  a_min in {0.05, 0.1, 0.2}: 27 configurations;
* PBIL-style resampling of DE offspring from p, frequency version sc, raw or band,
  rho in {0.05, 0.1, 0.2}: 9 configurations.

## Choice rule
For each configuration and dataset, Nogueira's stability estimate over the 30 runs is computed at
matched sizes k in {5, 10, 20, 50} with k <= D/2 (from each run, the final-front subset whose size
is closest to k; ties: lower training error), and averaged over the sizes. The stability gain of a
configuration is the mean over the 4 datasets of (its average stability - the core's).
A configuration is eligible if, on every pilot dataset, its median knee test error is not worse
than the core's by more than 1 percentage point. The eligible configuration with the largest
stability gain is chosen; ties are broken by smaller rho, then larger a_min. The choice is
committed before point 15 and used unchanged there, whatever its gain.
