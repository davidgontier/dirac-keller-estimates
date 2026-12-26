import numpy as np
import pytest

from dirac_keller import (
    critical_norm,
    critical_potential,
    norm_1d,
    potential_1d,
    solve_radial,
)


@pytest.mark.parametrize("p", [1.3, 2, 4])
@pytest.mark.parametrize("eigenvalue", [-0.7, 0, 0.6])
def test_theorem_1_3(p, eigenvalue):
    solution = solve_radial(1, p, eigenvalue)
    assert solution.norm == pytest.approx(norm_1d(p, eigenvalue), rel=1e-9)
    core = solution.potential > 1e-1 * solution.potential[0]
    exact = potential_1d(solution.r[core], p, eigenvalue)
    np.testing.assert_allclose(solution.potential[core], exact, rtol=1e-5)


@pytest.mark.parametrize("d, p", [(2, 2.2), (2, 3), (2, 7), (3, 3.2), (3, 4), (3, 8)])
def test_the_critical_solution_is_explicit(d, p):
    """Numerical evidence for the conjecture at the end of Section 5.4."""
    solution = solve_radial(d, p, -1)
    assert solution.norm == pytest.approx(critical_norm(d, p), rel=1e-9)
    core = solution.potential > 1e-1 * solution.potential[0]
    exact = critical_potential(solution.r[core], d, p)
    np.testing.assert_allclose(solution.potential[core], exact, rtol=1e-5)


def test_explicit_solution_in_the_lower_sector():
    """For d = 2, p = 3 and n = -1, the critical potential is V = 8 / (1 + 4 r^2)."""
    solution = solve_radial(2, 3, -1, "lower")
    assert solution.norm == pytest.approx((64 * np.pi) ** (1 / 3), rel=1e-9)
    core = solution.r < 5
    r = solution.r[core]
    np.testing.assert_allclose(solution.potential[core], 8 / (1 + 4 * r**2), rtol=1e-5)
    phi = -32 * r / (1 + 4 * r**2) ** 2
    np.testing.assert_allclose(solution.phi[core], phi, atol=1e-5)


@pytest.mark.parametrize("d, p", [(2, 2.5), (2, 5), (3, 3.5), (3, 5)])
def test_the_lower_sector_gives_a_larger_norm(d, p):
    for eigenvalue in (-1, 0, 0.5):
        upper = solve_radial(d, p, eigenvalue).norm
        assert solve_radial(d, p, eigenvalue, "lower").norm > upper


def test_the_norm_decreases_with_the_eigenvalue():
    norms = [solve_radial(3, 4, x).norm for x in (-1, -0.5, 0, 0.5, 0.9)]
    assert np.all(np.diff(norms) < 0)


def test_wrong_arguments():
    with pytest.raises(ValueError):
        solve_radial(3, 2.5, 0)
    with pytest.raises(ValueError):
        solve_radial(2, 3, 0, "middle")
