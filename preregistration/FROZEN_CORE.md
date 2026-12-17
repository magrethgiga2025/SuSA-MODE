# Frozen core after the corrected held-out experiments (2026-11-28)

Decisions, all with fixed reference fronts (ERRATUM_FRONTS.md):
- E2 Rule 1 (PREREGISTRATION_E2.md): keep KOA; KOA-S is not shown to be no worse.
- E2 Rule 2: SBX necessary; archive-guided DE partial (HV only); survival-based F/CR
  adaptation necessary; the archive in reproduction not necessary (inside KOA-S).
- E2b (PREREGISTRATION_E2_ADDENDUM.md): not met on HV (rank 1.6 vs 1.4, 0/10/0), so KOA is
  kept unchanged, including archive-based niche-targeted guides.
- Point 4 (PREREGISTRATION_P4.md and _ADDENDUM.md): scale-free normaliser adopted for KOA
  (0/10/0 on HV and IGD+, non-inferiority p = 5.6e-16 and 0.0026).

Frozen core = code name KOA-II-SF: archive-guided niche-targeted DE + SBX, adaptive pursuit
on survival rates, SHADE-type F/CR memory updated from surviving DE offspring, NSGA-III
selection with the scale-free normaliser, polynomial mutation.
