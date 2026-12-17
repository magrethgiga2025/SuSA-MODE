# Pre-registration: E3 (success signals) and E4 (objective rescaling)

Written before any E3 or E4 run. Revision plan points 7 and 8. Frozen core: SuSA-MODE
(code KOA-II-SF, tag susa-mode-frozen-v1). Analysis scripts: analyze_e3.py, analyze_e4.py.

## Configurations
In every variant only the success signal changes. It drives BOTH the DE/SBX allocation
(adaptive pursuit) and the F/CR memory; selection, operators and archive are unchanged.

| Name | Success of an offspring |
|---|---|
| SuSA-MODE | it survives NSGA-III environmental selection (the proposal) |
| SuSA-MODE-PD | it dominates its parent |
| SuSA-MODE-PND | it is not dominated by its parent |
| SuSA-MODE-ARC | it enters the bounded archive |
| SuSA-MODE-TCHraw | its Tchebycheff value on the parent's reference direction is lower than the parent's, raw objectives (ideal point subtracted) |
| SuSA-MODE-TCHnorm | the same on objectives normalised by the current ideal and nadir points |
| SuSA-MODE-THIN | it survives, thinned at random to the number of parent-dominance successes of that generation (per operator) |
| SuSA-MODE-FIX | control: survival-based allocation, F = 0.5 and CR = 0.9 fixed |
| SuSA-MODE-pymoo | E4 only: survival with pymoo's original normaliser |

## E3 design
The 16 benchmark problems of the paper, 30 paired seeds with shared initial populations,
N = 100, 300 generations, fixed reference fronts (ERRATUM_FRONTS.md). Primary indicators HV
and IGD+; IGD reported. Two-sided Wilcoxon signed-rank tests per problem, Holm correction over
all comparisons of SuSA-MODE with the 7 other configurations on the 16 problems (112 tests per
indicator); the comparison thinned survival vs parent dominance is its own Holm group.
Pooled tests use the 480 paired relative differences (difference / mean of the other
configuration on that problem, oriented so that positive = first configuration better).

## E3 decision rules
1. Survival vs each alternative signal (PD, PND, ARC, TCHraw, TCHnorm), separately on HV and IGD+:
   * non-inferior: no more significant losses than wins, and pooled one-sided Wilcoxon of
     (relative difference + 0.01) > 0 with p < 0.05 (margin 1%);
   * superior: non-inferior, more wins than losses, and pooled one-sided Wilcoxon of the relative
     difference > 0 with p < 0.05.
   A verdict holds only if it holds on both HV and IGD+.
   * C1 strong: superior to all five. C1 holds: at least non-inferior to all five (the paper
     names those it is superior to). C1 weakened: not non-inferior to at least one; the paper then
     names the better or equal signals and restricts the claim accordingly.
2. Why survival works (density): survival vs thinned survival, and thinned survival vs parent
   dominance (same number of successes). Fixed interpretation:
   survival superior to thinned only -> the larger number of successes explains the advantage;
   thinned superior to parent dominance only -> which offspring count as successes explains it;
   both -> both matter; neither -> no explanation is supported.
3. Survival-adapted F/CR vs fixed F/CR (control): reported with the same tests.
Reported: mean success rate per generation for each signal, ranks and Friedman tests.

## E4 design
Six problems (ZDT1, ZDT3, DTLZ2, DTLZ7, WFG4, WFG6); configurations SuSA-MODE, SuSA-MODE-pymoo,
-PD, -TCHraw, -TCHnorm, -FIX; 30 seeds. Every run is repeated on the problem with objectives
multiplied by factors a: power-of-two factors (1, 2^10, 2^-7), exact in floating point, and
general factors (1, 10^3, 10^-3). Metrics of a scaled run are computed on F / a against the
unscaled fixed front. A hash of the population is recorded in every generation.

## E4 decision rules
1. Exact invariance: SuSA-MODE is identical to its unscaled run in every generation of every run
   with power-of-two factors. If not, the paper claims invariance only up to rounding.
2. Sensitivity under general factors: per run, relative change |HV(scaled) - HV(unscaled)| /
   HV(unscaled) (and the same for IGD+). For each of SuSA-MODE-TCHraw, -pymoo, -PD and -TCHnorm,
   one-sided paired Wilcoxon test (180 pairs) that its change is larger than SuSA-MODE's; p < 0.05
   = more scale-sensitive. The prediction is yes for TCHraw and pymoo.
3. Reported: share of identical runs and median first differing generation per configuration,
   and the change of the fixed-F/CR control.

Any departure from these rules will be reported as such.
