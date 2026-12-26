"""Explicit formulas of the article, with the mass ``m = 1``.

They are proved to be optimal for ``d = 1`` (Theorem 1.3), and conjectured to be
optimal for ``d = 2`` and ``d = 3``, when ``eigenvalue = -1`` (Section 5.4).
"""

import numpy as np
from scipy.special import beta, gamma, hyp2f1


def norm_1d(p: float, eigenvalue: float) -> float:
    """Smallest norm ``alpha_D(eigenvalue, p)`` in dimension one (Theorem 1.3)."""
    if p < 1 or not -1 <= eigenvalue < 1:
        raise ValueError("We need p >= 1 and -1 <= eigenvalue < 1.")
    if p == 1:
        return float(np.arccos(eigenvalue))
    if eigenvalue == -1:
        return critical_norm(1, p)
    z = (1 - eigenvalue) / (1 + eigenvalue)
    power = ((1 + eigenvalue) / (p - 1)) ** (p - 1) * z ** (p - 0.5)
    power *= beta(0.5, p) * hyp2f1(0.5, p, p + 0.5, -z)
    return float(p * power ** (1 / p))


def potential_1d(x, p: float, eigenvalue: float) -> np.ndarray:
    """Optimal potential in dimension one, see (1.10) and (1.11)."""
    x = np.asarray(x, dtype=float)
    if eigenvalue == -1:
        return critical_potential(x, 1, p)
    gap = 1 - eigenvalue**2
    return p / (p - 1) * gap / (np.cosh(2 * np.sqrt(gap) * x / (p - 1)) + eigenvalue)


def critical_potential(r, d: int, p: float) -> np.ndarray:
    """Potential ``W_p`` of (5.7), for which -1 is an "eigenvalue"."""
    width = (p - d) / 2
    return p * width / (width**2 + np.asarray(r, dtype=float) ** 2)


def critical_norm(d: int, p: float) -> float:
    """Norm of ``W_p`` in ``L^p(R^d)``, see (5.8): an upper bound on alpha_*(p)."""
    if p <= d:
        raise ValueError("We need p > d.")
    power = np.pi ** (d / 2) * (2 / (p - d)) ** (p - d) * gamma(p - d / 2) / gamma(p)
    return float(p * power ** (1 / p))
