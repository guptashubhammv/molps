import numpy as np

from mp164.monitoring import psi


def test_psi_is_zero_for_same_data():
    base = np.random.default_rng(0).normal(0, 1, 2000)
    assert psi(base, base) < 1e-6


def test_psi_grows_with_shift():
    base = np.random.default_rng(0).normal(0, 1, 2000)
    assert psi(base, base + 0.2) < psi(base, base + 2)
    assert psi(base, base + 2) > 0.5
