# Pre-registration of experiment E2 (held-out component analysis)

Written before any E2 run. The analysis script `code/analyze_heldout.py` applies these rules exactly.

## Configurations (8)
| Name | Guide source | x_r2 source | Operators | F/CR |
|---|---|---|---|---|
| KOA-II (paper: KOA) | archive, niche-weighted | archive ∪ population | adaptive pursuit | survival-based SHADE |
| KOA-S | archive, uniform | archive ∪ population | fixed 50/50 | survival-based SHADE |
| KOA-S-ArchG-PopR2 | archive, uniform | population | fixed 50/50 | survival-based SHADE |
| KOA-S-PopG-ArchR2 | population | archive ∪ population | fixed 50/50 | survival-based SHADE |
| KOA-S-NoArchive | population | population | fixed 50/50 | survival-based SHADE |
| KOA-S-DEonly | archive, uniform | archive ∪ population | DE only | survival-based SHADE |
| KOA-S-SBXonly | – | – | SBX only | – |
| KOA-S-NoAdapt | archive, uniform | archive ∪ population | fixed 50/50 | F=0.5, CR=0.9 |

Note: the paper's current "KOA-PopGuide" takes both the guide and x_r2 from the population, so it equals KOA-NoArchive, not PopG-ArchR2.

## Problems (held out, never used for design or tuning)
DTLZ3, DTLZ5 (D=12); WFG2, WFG3, WFG5, WFG7, WFG8 (D=10); LSMOP5 (D=60); MaF2, MaF5 (D=M+9). M=3, N=100, 300 generations, 30 seeds, shared initial population per seed.

## Indicators and tests
- Primary: HV and IGD+. IGD reported only.
- Per problem: two-sided Wilcoxon signed-rank test on the paired runs; A12 effect size.
- Holm correction within one group per indicator: KOA-S vs the 7 other configurations on the 10 problems (70 tests). α = 0.05.
- Win or loss decided by the mean of the indicator.
- Average Friedman ranks of the 8 configurations over the 10 problems, with the Friedman test.

## Decision rules
1. **Adopt KOA-S** as the core if, on both HV and IGD+, its average rank is no worse than KOA's and it has no more significant losses than wins against KOA. If met on one indicator only: report both, keep KOA.
2. **A mechanism is necessary** if removing it gives a worse average rank than KOA-S and KOA-S has more significant wins than losses against the variant without it, on both HV and IGD+. One indicator only = "partial".
   - SBX → KOA-S-DEonly; archive-guided DE → KOA-S-SBXonly; adaptation → KOA-S-NoAdapt;
   - archive as guide → KOA-S-PopG-ArchR2; archive in x_r2 → KOA-S-ArchG-PopR2; any archive use → KOA-S-NoArchive.

## Consequences fixed in advance
- DE not necessary → drop archive-guided DE and claim C1; the paper rests on C2.
- Adaptation not necessary → remove it; report the success-signal study as experimental only.
- SBX not necessary → keep the DE-only core.
- Archive helps in neither role → draw guides from the population; keep the archive only for AFFG.

Any departure from these rules will be reported as such in the paper.
