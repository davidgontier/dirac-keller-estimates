from itertools import islice

import numpy as np
import pytest
from scipy import fft
from scipy.sparse.linalg import eigsh

from dirac_keller import (
    PlaneGrid,
    birman_schwinger,
    optimal_potential,
    self_consistent_iterations,
    solve_radial,
)


def random_spinor(grid, seed=0):
    real, imaginary = np.random.default_rng(seed).normal(size=(2, *grid.shape))
    return real + 1j * imaginary


def apply_dirac(grid, psi):
    f = fft.fft2(psi)
    return fft.ifft2(
        np.stack([f[0] + grid.symbol * f[1], np.conj(grid.symbol) * f[0] - f[1]])
    )


def test_resolvent():
    grid = PlaneGrid(24, 5)
    psi = random_spinor(grid)
    image = grid.resolvent(psi, 0.3)
    np.testing.assert_allclose(apply_dirac(grid, image) - 0.3 * image, psi, atol=1e-12)


@pytest.mark.parametrize("operator, eigenvalue", [("dirac", -0.4), ("schrodinger", -2)])
def test_birman_schwinger_is_symmetric(operator, eigenvalue):
    grid = PlaneGrid(16, 4)
    potential = np.exp(-(grid.radius() ** 2))
    matrix = birman_schwinger(grid, potential, eigenvalue, operator)
    dense = matrix @ np.eye(matrix.shape[0])
    np.testing.assert_allclose(dense, dense.conj().T, atol=1e-13)


def test_the_spectrum_is_antisymmetric():
    """The spectra for the eigenvalues x and -x are opposite."""
    grid = PlaneGrid(32, 8)
    potential = 2 * np.exp(-(grid.radius() ** 2) / 4)
    largest = eigsh(birman_schwinger(grid, potential, 0.4), 3, which="LA")[0]
    smallest = eigsh(birman_schwinger(grid, potential, -0.4), 3, which="SA")[0]
    np.testing.assert_allclose(np.sort(largest), np.sort(-smallest), rtol=1e-8)


def test_the_largest_eigenvalue_increases():
    grid = PlaneGrid(48, 8)
    potential = np.random.default_rng(1).random((48, 48))
    iterates = list(islice(self_consistent_iterations(grid, 3, 0.2, potential), 15))
    assert np.all(np.diff([iterate.largest for iterate in iterates]) > -1e-10)
    for iterate in iterates:
        assert grid.norm(iterate.potential, 3) == pytest.approx(1)


@pytest.mark.parametrize("p, eigenvalue", [(3, 0), (5, 0.4)])
def test_the_optimal_potential_is_radial(p, eigenvalue):
    """Numerical evidence only, starting from a random potential (Appendix B)."""
    grid = PlaneGrid(90, 11)
    potential = np.random.default_rng(2).random((90, 90))
    state = optimal_potential(grid, p, eigenvalue, potential)
    radial = solve_radial(2, p, eigenvalue)
    assert 1 / state.largest == pytest.approx(radial.norm, rel=1e-7)
