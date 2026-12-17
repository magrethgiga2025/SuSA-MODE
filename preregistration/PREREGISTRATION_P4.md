# Pre-registration: point 4, scale-free NSGA-III normaliser (written before any run with it)

Frozen core after E2/E2b: KOA-II-PopGuide (archive not used in reproduction).
New configurations (code: utils/scalefree_norm.py, algorithms/nsga3_de.py):
- KOA-II-PopGuide-SF: the core with the scale-free normaliser (extreme points, zero
  threshold, intercept and range checks in range units; ill-conditioned planes (cond > 1e10)
  treated as failed).
- NSGA3-DE and NSGA3-DE-SF: NSGA-III with DE/rand/1/bin (F = 0.5, CR = 0.9) and polynomial
  mutation, with pymoo's and with the scale-free normaliser.

Problems, seeds, budget: the 10 held-out problems of E2, 30 paired seeds, shared initial
populations, N = 100, 300 generations. Indicators: HV and IGD+ (decision), IGD (reported).

Decision rule. Adopt the scale-free normaliser in the frozen core if, for both HV and IGD+,
(a) KOA-II-PopGuide-SF has no significant loss against KOA-II-PopGuide on any problem
    (two-sided Wilcoxon signed-rank, Holm over the 10 problems, alpha = 0.05), and
(b) it is non-inferior overall: one-sided Wilcoxon signed-rank test on all 300 paired
    relative differences (difference / mean of the original on that problem, oriented so
    that positive = scale-free better) shifted by the margin 0.01, p < 0.05.
Otherwise keep pymoo's normaliser and claim exact scale invariance only for the idealised
normaliser. NSGA3-DE vs NSGA3-DE-SF and core vs NSGA3-DE are reported, not used for decisions.

Invariance check (verify_scale_invariance.py), reported: with the scale-free normaliser and
power-of-two factors, runs must be bit-identical to the unscaled runs.
