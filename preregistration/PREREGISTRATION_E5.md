# Pre-registration: final benchmark study E5 (revision points 16 and 17)

Written before any E5 run. Committed with `run_e5.py`, `config_e5.py`, `analyze_e5.py`,
`algorithms/moead_de.py` and `algorithms/factory.py`; the SHA-256 hashes of this file and of
`analyze_e5.py` are cited in the response letter.

## Why E5 is needed
The benchmark numbers in the submitted manuscript were not produced by the frozen algorithm: most
main-table runs predate the scale-free normaliser (only the WFG rows were rerun with the fixed fronts),
and the many-objective rerun used pymoo's normaliser. E5 regenerates every benchmark result with the
frozen SuSA-MODE (tag `susa-mode-frozen-v1`) and adds the baselines requested in point 11.

## Protocol (unchanged from the original study)
N = 100, 300 generations, 30,000 evaluations per run including the initial population; 30 paired
seeds; one shared initial population per (problem, seed) for every algorithm; exact reference
directions with N points for every M; fixed reference fronts (ERRATUM_FRONTS.md; WFG4 at every M
from the exact construction); bound handling by clipping for every algorithm. Output = the
non-dominated subset of the final population, for every algorithm.

## Groups
| Group | Problems | Algorithms | Runs |
|---|---|---|---|
| main | 16 benchmark problems | 12 (below) | 5,760 |
| many | DTLZ2, DTLZ7, WFG4, MaF4 at M = 3, 5, 8, 10 | 12 | 5,760 |
| dtlz6 | DTLZ6 | SuSA-MODE-MID (midpoint repair) | 30 |
| sens | DTLZ2, DTLZ7, WFG6, WFG9, MaF4, LSMOP9 | SuSA-MODE, H in {2, 5, 10, 20} x N_A/N in {0.5, 1, 1.5, 2} | 2,880 |
| runtime | the same six problems | 12 | 360 (5 seeds, few workers) |

Algorithms: SuSA-MODE; NSGA-II, NSGA-III, MOEA/D, RVEA, AGE-MOEA-II, CMOPSO, SMS-EMOA, GDE3 (as in the
original study); NSGA3-DE-SF (NSGA-III with DE/rand/1/bin under the same scale-free normaliser);
MOEA/D-DE and MOEA/D-FRRMAB (written from the original papers, `algorithms/moead_de.py`, with clipping
as the bound rule). AR-MOEA and two or three recent methods will be added by a dated addendum to this
file, committed before their runs; they are then analysed with the same rules.

## Indicators
HV (reference point 1.1 x the nadir of the reference front; pymoo, cross-checked with moocore),
IGD+ (primary, Pareto-compliant), IGD (reported for continuity). Many group: also HVn, the HV after
normalising by the ideal and nadir of the reference front with reference point 1.1 in every objective.
Convergence: IGD and IGD+ of the population's non-dominated set every 10 generations in all 30 runs.

## Statistics (point 17)
* Per problem: two-sided Wilcoxon signed-rank test on the 30 paired seeds, A12 effect size.
* Holm correction within one family = one group x one indicator (all problems x baselines), never
  across the whole paper.
* Across problems: Friedman test on problem means; Holm-adjusted comparisons of mean ranks with
  SuSA-MODE as control; Nemenyi critical difference for the CD diagrams.
* Bayesian signed-rank test (Benavoli et al. 2017) on per-problem relative differences, region of
  practical equivalence +-1 %, in the supplement.
* alpha = 0.05; non-inferiority margin 1 % (relative), one-sided.

## Hypotheses and decision rules
* **E5-1 (competitiveness, main group).** For HV and for IGD+, no baseline has a mean Friedman rank
  significantly better than SuSA-MODE (Holm-adjusted post hoc, alpha = 0.05). Reported with W/T/L
  and the Bayesian probabilities whatever the outcome.
* **E5-2 (gain beyond the normaliser).** SuSA-MODE has more significant wins than losses against
  NSGA3-DE-SF on HV and on IGD+ (main group). If not, the paper states that the benchmark gains are
  not shown to come from more than the shared normaliser.
* **E5-3 (DTLZ6 bound repair).** SuSA-MODE with midpoint repair is non-inferior to SuSA-MODE with
  clipping on DTLZ6 in IGD+ (margin 1 %, one-sided Wilcoxon over paired seeds). If not, the paper
  states that the DTLZ6 result depends on clipping.
* **E5-4 (many objectives).** As E5-1 for the many group, on HV, HVn and IGD+.
* Descriptive: sensitivity of median IGD+ to H and N_A/N relative to the default (H = 5, N_A/N = 1);
  runtime per run; explanations of the weak results (ZDT3, WFG1, LSMOP9, DTLZ7 regions) from the saved
  final fronts.

## Decisions fixed now
* "Large-scale" is dropped for the 60-variable LSMOP problems; no larger runs are made.
* Failed runs are rerun with the same seed; a run that still fails is reported and its (problem,
  seed) pair is dropped from the paired tests for that comparison only.
