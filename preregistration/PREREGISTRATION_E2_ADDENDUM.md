# Addendum to PREREGISTRATION_E2.md (written after the E2 results, before this follow-up run)

E2 gave two pre-registered verdicts that point in different directions:
- Rule 1: KEEP KOA (KOA-S not shown to be no worse).
- Rule 2: the archive helps in neither role (tested inside KOA-S), with the fixed consequence
  "draw guides from the population; keep the archive only for AFFG".

The configuration that applies both verdicts, KOA with population guides and population x_r2
(code name KOA-II-PopGuide, archive not used in reproduction), was not part of E2.
Follow-up E2b runs it on the same 10 held-out problems with the same 30 seeds and initial populations.

Decision rule (same form as Rule 1): adopt KOA-II-PopGuide as the final core, with the archive kept
only as the memory behind AFFG, if on both HV and IGD+ its average rank against KOA is no worse and
it has no more significant losses than wins (two-sided Wilcoxon, Holm over the 10 problems per
indicator, alpha = 0.05, direction by mean). Otherwise keep KOA unchanged and report the
archive result of E2 as holding for the simplified core only.

This follow-up is reported as a confirmatory test added after E2, not as part of the original plan.
