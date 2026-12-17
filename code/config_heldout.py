"""
Held-out problems for the component study (revision point 3, experiment E2).
None of these problems was used to design or tune KOA. Same budget as the
main study: N = 100, 300 generations, 30 paired seeds with shared initial
populations.
"""
from config import POP_SIZE, N_ARCHIVE, N_GEN, N_RUNS, FE_BUDGET, build_problem as _build_main

HELDOUT_PROBLEMS = [
    ("DTLZ3",  3, "dtlz",  dict(name="dtlz3", n_var=12, n_obj=3)),
    ("DTLZ5",  3, "dtlz",  dict(name="dtlz5", n_var=12, n_obj=3)),
    ("WFG2",   3, "wfg",   dict(name="wfg2", n_var=10, n_obj=3)),
    ("WFG3",   3, "wfg",   dict(name="wfg3", n_var=10, n_obj=3)),
    ("WFG5",   3, "wfg",   dict(name="wfg5", n_var=10, n_obj=3)),
    ("WFG7",   3, "wfg",   dict(name="wfg7", n_var=10, n_obj=3)),
    ("WFG8",   3, "wfg",   dict(name="wfg8", n_var=10, n_obj=3)),
    ("LSMOP5", 3, "lsmop", dict(which=5, n_obj=3, n_var=60)),
    ("MaF2",   3, "maf_x", dict(which=2, n_obj=3, n_var=None)),
    ("MaF5",   3, "maf_x", dict(which=5, n_obj=3, n_var=None)),
]

E2_ALGORITHMS = ["KOA-II", "KOA-S", "KOA-S-ArchG-PopR2", "KOA-S-PopG-ArchR2",
                 "KOA-S-NoArchive", "KOA-S-DEonly", "KOA-S-SBXonly", "KOA-S-NoAdapt"]


def build_problem(kind, kwargs):
    if kind == "maf_x":
        from problems.maf_extra import MaF2, MaF5
        cls = {2: MaF2, 5: MaF5}[kwargs["which"]]
        return cls(n_obj=kwargs["n_obj"], n_var=kwargs["n_var"])
    return _build_main(kind, kwargs)
