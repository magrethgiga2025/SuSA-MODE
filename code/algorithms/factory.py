"""
Algorithm factory -- KOA Final V3, plus 8 baselines
(SMS-EMOA and GDE3 added in the revision).

FIXES APPLIED (see README_FIXES.md):

FIX 9 -- Baseline population-size fairness. For M=3, das-dennis with
  n_partitions=12 produces C(14,2)=91 reference directions, not 100.
  NSGA-III and RVEA were built WITHOUT an explicit `pop_size`, so pymoo
  silently defaulted their population to 91 (=len(ref_dirs)), while KOA
  and NSGA-II/CMOPSO/AGE-MOEA2 ran at 100. MOEA/D ties its population
  size to the reference-direction count by design (one subproblem per
  direction) and has no independent `pop_size` knob at all.

  Fixed by:
    (a) generating reference directions with the Riesz s-Energy method
        (`get_reference_directions("energy", n_obj, pop_size, seed=1)`),
        which accepts an exact point count for any n_obj -- so the
        reference-direction set itself has exactly `pop_size` members
        for every M, instead of whatever a das-dennis partitioning
        happens to produce; and
    (b) passing `pop_size=pop_size` explicitly to NSGA-III and RVEA as
        a second, redundant safeguard in case (a) is ever bypassed.

  With this fix, every algorithm -- KOA, NSGA-II, NSGA-III, MOEA/D, RVEA,
  AGE-MOEA2, CMOPSO -- runs with exactly `pop_size` individuals per
  generation for every M, so every algorithm consumes exactly
  pop_size * (n_gen + 1) function evaluations for identical (n_gen,
  pop_size) settings (see config.FE_BUDGET).

FIX (common initialisation) -- `init_X`, when supplied, is threaded
  through to every algorithm's `sampling` parameter (pymoo accepts a
  plain ndarray there) so every algorithm in a given (problem, seed)
  comparison starts from the IDENTICAL initial population, strengthening
  the paired-seed comparison beyond "same seed" to "same seed AND same
  initial population".
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from functools import lru_cache
import numpy as np
from pymoo.util.ref_dirs import get_reference_directions


@lru_cache(maxsize=None)
def _exact_ref_dirs_cached(n_obj, n_points, seed):
    """Cached core of _exact_ref_dirs. The Riesz s-Energy method used
    for n_obj>=3 takes several seconds per call and is deterministic
    given (n_obj, n_points, seed), so every run at a given (M, pop_size)
    reuses the same computed directions instead of repeating an
    expensive optimisation on every one of the 30 seeds x 7 algorithms."""
    if n_obj == 2:
        return get_reference_directions("das-dennis", n_obj,
                                         n_partitions=n_points - 1)
    return get_reference_directions("energy", n_obj, n_points, seed=seed)


def _exact_ref_dirs(n_obj, n_points, seed=1):
    """Reference directions with EXACTLY n_points members, for any n_obj.

    For n_obj == 2, das-dennis with n_partitions = n_points-1 already
    gives exactly n_points points and is deterministic / cheap, so we
    keep using it there. For n_obj >= 3 we use the Riesz s-Energy method,
    which accepts an arbitrary point count directly (Fix 9), instead of
    das-dennis's fixed-partition combinatorics that generally cannot hit
    an arbitrary target count exactly. Cached (see _exact_ref_dirs_cached)
    since this is otherwise a repeated multi-second cost per run.
    """
    return _exact_ref_dirs_cached(n_obj, n_points, seed).copy()


def build_algorithm(name, n_obj=3, pop_size=100, n_archive=120, seed=None,
                     init_X=None):

    if name == "KOA":
        from algorithms.koa_final_v3 import KOAFinalV3
        return KOAFinalV3(pop_size=pop_size, n_archive=n_archive, seed=seed,
                           init_X=init_X)

    elif name == "KOA-S" or name.startswith("KOA-S-"):
        # Revision point 2/3: simplified core KOA-S = uniform archive guide,
        # fixed 50/50 split between DE and SBX, survival-based F/CR adaptation,
        # archive allowed in the second difference vector. The other entries
        # remove one element of KOA-S (leave-one-out) or vary the two uses of
        # the archive (2x2 design: guide source x source of x_r2).
        from algorithms.koa2 import KOA2
        ref_dirs = _exact_ref_dirs(n_obj, pop_size)
        core = {"guide": "uniform", "alloc": "fixed", "p_fixed": 0.5, "r2_source": "archive"}
        variants = {
            "KOA-S":             {},                                              # archive guide, archive in x_r2
            "KOA-S-ArchG-PopR2": {"r2_source": "population"},                     # archive guide, x_r2 from population
            "KOA-S-PopG-ArchR2": {"guide": "population"},                         # population guide, archive in x_r2
            "KOA-S-NoArchive":   {"guide": "population", "r2_source": "population"},  # no archive in reproduction
            "KOA-S-DEonly":      {"p_fixed": 1.0},                                # remove SBX
            "KOA-S-SBXonly":     {"p_fixed": 0.0},                                # remove DE
            "KOA-S-NoAdapt":     {"adapt_params": False},                         # F=0.5, CR=0.9 fixed
        }
        return KOA2(ref_dirs, pop_size=pop_size, sampling=init_X, seed=seed,
                    **{**core, **variants[name]})

    elif name in ("NSGA3-DE", "NSGA3-DE-SF"):
        # closest baseline: NSGA-III with DE/rand/1/bin (revision points 4 and 11)
        from algorithms.nsga3_de import NSGA3DE
        return NSGA3DE(_exact_ref_dirs(n_obj, pop_size), pop_size=pop_size, sampling=init_X,
                       seed=seed, normaliser="scalefree" if name.endswith("-SF") else "pymoo")

    elif name.startswith("SuSA-MODE") and "+AFFG" in name:
        # SuSA-MODE+AFFG[-mode-freq-rho-amin[-source]], e.g. SuSA-MODE+AFFG-filter-sc-0.1-0.1
        core, spec = name.split("+AFFG", 1)
        parts = [x for x in spec.split("-") if x]
        opts = {"mode": "filter", "freq": "sc", "rho": 0.1, "a_min": 0.1, "source": "archive"}
        for key, val in zip(("mode", "freq", "rho", "a_min", "source"), parts):
            opts[key] = float(val) if key in ("rho", "a_min") else val
        alg = build_algorithm(core, n_obj=n_obj, pop_size=pop_size, n_archive=n_archive,
                              seed=seed, init_X=init_X)
        alg.affg_opts = opts
        return alg

    elif name == "SuSA-MODE" or name.startswith("SuSA-MODE-"):
        # Frozen core (FROZEN_CORE.md) = code label KOA-II with the scale-free normaliser.
        # Suffixes (combinable, e.g. "SuSA-MODE-TCHraw"): success signal for E3/E4
        #   PD parent dominance, PND parent non-dominance, ARC archive entry,
        #   TCHraw / TCHnorm Tchebycheff improvement, THIN survival thinned to the PD count;
        #   FIX fixed F = 0.5, CR = 0.9 (no F/CR adaptation); pymoo = pymoo's normaliser;
        #   DEonly / SBXonly: fixed allocation to one operator (point 15 controls).
        from algorithms.koa2 import KOA2
        codes = {"PD": "parent_dom", "PND": "parent_nondom", "ARC": "archive",
                 "TCHraw": "tch_raw", "TCHnorm": "tch_norm", "THIN": "survival_thin"}
        kw = {"normaliser": "scalefree", "success": "survival"}
        for part in [x for x in name[len("SuSA-MODE"):].split("-") if x]:
            if part in codes:
                kw["success"] = codes[part]
            elif part == "FIX":
                kw["adapt_params"] = False
            elif part == "pymoo":
                kw["normaliser"] = "pymoo"
            elif part == "DEonly":                   # point 15 controls: one operator only
                kw.update(alloc="fixed", p_fixed=1.0)
            elif part == "SBXonly":
                kw.update(alloc="fixed", p_fixed=0.0)
            elif part == "MID":                      # E5 DTLZ6 check: midpoint bound repair instead of clipping
                kw["repair"] = "midpoint"
            elif part[0] == "H" and part[1:].isdigit():          # E5 sensitivity: memory size H
                kw["H"] = int(part[1:])
            elif part[0] == "A" and part[1:].replace(".", "", 1).isdigit():   # E5 sensitivity: N_A / N
                kw["archive_ratio"] = float(part[1:])
            else:
                raise ValueError(f"unknown SuSA-MODE suffix {part!r} in {name!r}")
        return KOA2(_exact_ref_dirs(n_obj, pop_size), pop_size=pop_size, sampling=init_X,
                    seed=seed, **kw)

    elif name == "KOA-II" or name.startswith("KOA-II-"):
        # KOA-II (redesign after the v3 ablation): same shared initial
        # population, population size and exact reference directions
        # as NSGA-III / MOEA/D / RVEA.
        from algorithms.koa2 import KOA2
        ref_dirs = _exact_ref_dirs(n_obj, pop_size)
        variants = {
            "KOA-II":            {},
            "KOA-II-Uniform":    {"guide": "uniform"},
            "KOA-II-PopGuide":   {"guide": "population"},
            "KOA-II-FixedAlloc": {"alloc": "fixed", "p_fixed": 0.5},
            "KOA-II-NoAdapt":    {"adapt_params": False},
            "KOA-II-DEonly":     {"alloc": "fixed", "p_fixed": 1.0},
            "KOA-II-SBXonly":    {"alloc": "fixed", "p_fixed": 0.0},
        }
        sf = name.endswith("-SF")                   # "-SF": scale-free normaliser (point 4)
        base = name[:-3] if sf else name
        return KOA2(ref_dirs, pop_size=pop_size, sampling=init_X, seed=seed,
                    normaliser="scalefree" if sf else "pymoo", **variants[base])

    elif name in ("PREA", "LMPFE", "RVEA-iGNG"):
        # Recent methods (E5 addendum 2), ports of the PlatEMO sources (algorithms/recent.py).
        return {"standalone": name, "ref_dirs": _exact_ref_dirs(n_obj, pop_size)}

    elif name == "AR-MOEA":
        # Revision point 11 baseline, port of the PlatEMO implementation (algorithms/armoea.py).
        return {"standalone": name, "ref_dirs": _exact_ref_dirs(n_obj, pop_size)}

    elif name in ("MOEA/D-DE", "MOEA/D-FRRMAB"):
        # Revision point 11 baselines, steady-state, written from the papers (algorithms/moead_de.py).
        # They are not pymoo algorithms: the E5 runner calls moead_de.run_standalone with this spec.
        return {"standalone": name, "ref_dirs": _exact_ref_dirs(n_obj, pop_size)}

    elif name == "NSGA-II":
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.lhs import LHS
        sampling = init_X if init_X is not None else LHS()
        return NSGA2(pop_size=pop_size, sampling=sampling,
                     crossover=SBX(prob=0.9, eta=15),
                     mutation=PM(eta=20), eliminate_duplicates=True)

    elif name == "NSGA-III":
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.lhs import LHS
        ref_dirs = _exact_ref_dirs(n_obj, pop_size)          # Fix 9(a)
        sampling = init_X if init_X is not None else LHS()
        return NSGA3(ref_dirs=ref_dirs, pop_size=pop_size,   # Fix 9(b)
                     sampling=sampling,
                     crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))

    elif name == "MOEA/D":
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.operators.sampling.lhs import LHS
        ref_dirs = _exact_ref_dirs(n_obj, pop_size)          # Fix 9(a)
        sampling = init_X if init_X is not None else LHS()
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=15,
                     decomposition=None, prob_neighbor_mating=0.9,
                     sampling=sampling)

    elif name == "RVEA":
        from pymoo.algorithms.moo.rvea import RVEA
        from pymoo.operators.sampling.lhs import LHS
        ref_dirs = _exact_ref_dirs(n_obj, pop_size)          # Fix 9(a)
        sampling = init_X if init_X is not None else LHS()
        return RVEA(ref_dirs=ref_dirs, pop_size=pop_size,    # Fix 9(b)
                    sampling=sampling)

    elif name == "AGE-MOEA2":
        sampling = init_X
        try:
            from pymoo.algorithms.moo.age2 import AGEMOEA2
            import utils.agemoea_safe  # noqa: F401  guard for the ZDT2 division by zero
            return (AGEMOEA2(pop_size=pop_size, sampling=sampling)
                    if sampling is not None else AGEMOEA2(pop_size=pop_size))
        except Exception:
            from pymoo.algorithms.moo.age import AGEMOEA
            return (AGEMOEA(pop_size=pop_size, sampling=sampling)
                    if sampling is not None else AGEMOEA(pop_size=pop_size))

    elif name == "CMOPSO":
        from pymoo.algorithms.moo.cmopso import CMOPSO
        if init_X is not None:
            return CMOPSO(pop_size=pop_size, sampling=init_X)
        return CMOPSO(pop_size=pop_size)

    elif name == "SMS-EMOA":
        # Added baseline (revision): indicator-based EMOA, same variation
        # operators and shared initial population as NSGA-II/NSGA-III.
        # pymoo generates pop_size offspring per generation (n_offsprings
        # defaults to pop_size), so the FE budget is identical to the others.
        from pymoo.algorithms.moo.sms import SMSEMOA
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.lhs import LHS
        sampling = init_X if init_X is not None else LHS()
        return SMSEMOA(pop_size=pop_size, sampling=sampling,
                       crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))

    elif name == "GDE3":
        # Added baseline (revision): Generalized Differential Evolution 3
        # (Kukkonen & Lampinen 2005), from the pymoode package
        # (pip install pymoode). DE/rand/1/bin with F = CR = 0.5;
        # pop_size trial vectors per generation -> identical FE budget.
        from pymoode.algorithms import GDE3
        from pymoo.operators.sampling.lhs import LHS
        sampling = init_X if init_X is not None else LHS()
        return GDE3(pop_size=pop_size, sampling=sampling,
                    variant="DE/rand/1/bin", F=0.5, CR=0.5)

    raise ValueError(f"Unknown algorithm: {name}")
