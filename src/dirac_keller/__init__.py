"""Keller estimates for the eigenvalues in the gap of Dirac operators.

Companion code of J. Dolbeault, D. Gontier, F. Pizzichillo and H. Van Den Bosch,
"Keller and Lieb-Thirring estimates of the eigenvalues in the gap of Dirac operators",
2023, https://arxiv.org/abs/2210.03091. Equation numbers refer to the journal version.
"""

from dirac_keller.explicit import (
    critical_norm,
    critical_potential,
    norm_1d,
    potential_1d,
)
from dirac_keller.plane import (
    PlaneGrid,
    birman_schwinger,
    optimal_potential,
    self_consistent_iterations,
)
from dirac_keller.radial import RadialSolution, solve_radial

__all__ = [
    "PlaneGrid",
    "RadialSolution",
    "birman_schwinger",
    "critical_norm",
    "critical_potential",
    "norm_1d",
    "optimal_potential",
    "potential_1d",
    "self_consistent_iterations",
    "solve_radial",
]

__version__ = "1.0.0"
