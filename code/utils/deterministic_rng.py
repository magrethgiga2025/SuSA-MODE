"""Make one pymoo/pymoode run repeatable under its seed.

pymoo 0.6.1.6 seeds only the algorithm's own generator (np.random.default_rng(seed)). Two baselines
draw random numbers elsewhere, so the same seed gave different runs:
  * GDE3 (pymoode) draws from NumPy's global generator, which pymoo no longer seeds;
  * CMOPSO (pymoo) calls self.survival.do() without random_state, so pymoo's
    @default_random_state fallback creates a fresh, unseeded np.random.default_rng() each generation.
Inside `with deterministic_rng(seed):` the global generator is seeded and every unseeded
np.random.default_rng() call gets a generator drawn from one master stream seeded by `seed`.
Tested: GDE3 and CMOPSO repeat exactly under the same seed, also with other runs in between,
and differ between seeds.
"""
import contextlib
import numpy as np

_ORIG_DEFAULT_RNG = np.random.default_rng


@contextlib.contextmanager
def deterministic_rng(seed):
    master = _ORIG_DEFAULT_RNG([int(seed), 20261214])

    def _det(seed_=None, *args, **kwargs):
        if seed_ is None:
            seed_ = int(master.integers(2**63))
        return _ORIG_DEFAULT_RNG(seed_, *args, **kwargs)

    old_state = np.random.get_state()
    np.random.seed(int(seed))
    np.random.default_rng = _det
    try:
        yield
    finally:
        np.random.default_rng = _ORIG_DEFAULT_RNG
        np.random.set_state(old_state)
