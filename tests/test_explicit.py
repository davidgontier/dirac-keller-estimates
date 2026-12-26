import numpy as np
import pytest
from scipy.integrate import quad

from dirac_keller import critical_norm, critical_potential, norm_1d, potential_1d


@pytest.mark.parametrize("p", [1.2, 2, 4.5])
@pytest.mark.parametrize("eigenvalue", [-1, -0.6, 0, 0.8])
def test_norm_1d_is_the_norm_of_the_potential(p, eigenvalue):
    # The decay is exponential, except for the eigenvalue -1.
    end = np.inf if eigenvalue == -1 else 60
    integral = 2 * quad(lambda x: potential_1d(x, p, eigenvalue) ** p, 0, end)[0]
    assert integral ** (1 / p) == pytest.approx(norm_1d(p, eigenvalue), rel=1e-7)


def test_norm_1d_is_continuous_at_the_end_points():
    assert norm_1d(2, -1 + 1e-10) == pytest.approx(norm_1d(2, -1), rel=1e-4)
    assert norm_1d(1 + 1e-7, 0.3) == pytest.approx(np.arccos(0.3), rel=1e-5)


def test_critical_norm_1d_limits():
    """Limits given in the caption of Figure 1."""
    assert critical_norm(1, 1 + 1e-8) == pytest.approx(np.pi, rel=1e-6)
    assert critical_norm(1, 160) == pytest.approx(2, abs=0.1)


@pytest.mark.parametrize("d, p", [(2, 2.3), (2, 5), (3, 3.4), (3, 6)])
def test_critical_norm_is_the_norm_of_the_potential(d, p):
    area = {2: 2 * np.pi, 3: 4 * np.pi}[d]
    integral = quad(
        lambda r: area * r ** (d - 1) * critical_potential(r, d, p) ** p, 0, np.inf
    )[0]
    assert integral ** (1 / p) == pytest.approx(critical_norm(d, p), rel=1e-7)


def test_critical_norm_limits():
    """Limits when p goes to d, given after Lemma 5.1."""
    assert critical_norm(2, 2 + 1e-8) == pytest.approx(2 * np.sqrt(np.pi), rel=1e-6)
    limit = 3 * (np.pi / 2) ** (2 / 3)
    assert critical_norm(3, 3 + 1e-8) == pytest.approx(limit, rel=1e-6)


def test_wrong_arguments():
    with pytest.raises(ValueError):
        critical_norm(2, 2)
    with pytest.raises(ValueError):
        norm_1d(2, 1)
