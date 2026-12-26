"""Radial solutions of the nonlinear Dirac equation, by a shooting method.

With the mass ``m = 1``, we look for solutions of ``(D - V) psi = eigenvalue * psi``,
where ``V = |psi|^(2/(p-1))``. The radial parts ``(phi, chi)`` of the spinor solve

    phi' = a(r) phi - (eigenvalue + 1 + V) chi,
    chi' = b(r) chi + (eigenvalue - 1 + V) phi,

with ``V = (phi^2 + chi^2)^(1/(p-1))``. We consider two angular sectors:

- ``upper``: ``a = 0`` and ``b = -(d-1)/r``. This is ``n = 0`` in (5.4) for ``d = 2``,
  ``kappa = 1`` in (5.5) for ``d = 3``, and the equation (5.1) for ``d = 1``.
- ``lower``: ``a = -(d-1)/r`` and ``b = 0``. This is ``n = -1`` or ``kappa = -1``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

SPHERE_AREA = {1: 2.0, 2: 2 * np.pi, 3: 4 * np.pi}
SECTORS = ("upper", "lower")


@dataclass(frozen=True)
class RadialSolution:
    """A solution of the nonlinear Dirac equation, on a grid of radii.

    Attributes
    ----------
    norm : float
        Norm of the potential in ``L^p(R^d)``.
    r, phi, chi, potential : ndarray
        Radii, components of the spinor, and potential ``V``.
    """

    norm: float
    r: np.ndarray
    phi: np.ndarray
    chi: np.ndarray
    potential: np.ndarray


def _integrate(height, d, p, eigenvalue, sector, r_max):
    """Solve the initial value problem with ``V(0) = height``.

    Returns the solution, and an integer: 1 if ``height`` is too large, -1 if it is too
    small, and 0 if the solution goes to zero until ``r_max``.
    """
    power, delta, area = 1 / (p - 1), d - 1, SPHERE_AREA[d]
    plus, minus = eigenvalue + 1, eigenvalue - 1
    amplitude = height ** ((p - 1) / 2)
    r_min = 1e-5 / (1 + height)
    is_upper = sector == "upper"

    # The last variable is the integral of V^p on a ball.
    def equation(r, y):
        phi, chi, _ = y
        v = (phi * phi + chi * chi) ** power
        d_phi, d_chi = -(plus + v) * chi, (minus + v) * phi
        if is_upper:
            d_chi -= delta / r * chi
        else:
            d_phi -= delta / r * phi
        return d_phi, d_chi, area * r**delta * v**p

    def phi_is_zero(r, y):
        return y[0]

    def chi_is_zero(r, y):
        return y[1]

    # The component which vanishes at the origin is linear for small r.
    slope = amplitude * r_min / d
    integral = area * r_min**d / d * height**p
    if is_upper:
        start = (amplitude, (minus + height) * slope, integral)
    else:
        start = (-(plus + height) * slope, amplitude, integral)
        # Here chi changes sign once, and then both components are negative.
        phi_is_zero.direction = chi_is_zero.direction = 1
    phi_is_zero.terminal = chi_is_zero.terminal = True

    solution = solve_ivp(
        equation,
        (r_min, r_max),
        start,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        events=(phi_is_zero, chi_is_zero),
    )
    if len(solution.t_events[0]):
        return solution, 1
    if len(solution.t_events[1]):
        return solution, -1
    # The other solutions oscillate around the constant potential 1 - eigenvalue.
    phi, chi, _ = solution.y[:, -1]
    is_small = (phi**2 + chi**2) ** power < (1 - eigenvalue) / 2
    return solution, 0 if is_small else -1


def solve_radial(
    d: int,
    p: float,
    eigenvalue: float,
    sector: str = "upper",
    *,
    r_max: float = 1e4,
) -> RadialSolution:
    """Find the first solution which goes to zero at infinity, by bisection.

    The norm of its potential is an upper bound on the smallest norm
    ``alpha_D(eigenvalue, p)`` for which ``eigenvalue`` can be reached.

    Parameters
    ----------
    d : int
        Dimension: 1, 2 or 3.
    p : float
        Exponent of the norm of the potential, with ``p > d``.
    eigenvalue : float
        Eigenvalue in the gap, with ``-1 <= eigenvalue < 1``.
    sector : {"upper", "lower"}
        Component of the spinor which does not vanish at the origin.
    r_max : float
        The equation is solved on the ball of radius ``r_max``.
    """
    if d not in SPHERE_AREA or p <= d or not -1 <= eigenvalue < 1:
        raise ValueError("We need d in (1, 2, 3), p > d and -1 <= eigenvalue < 1.")
    if sector not in SECTORS:
        raise ValueError(f"The sector must be one of {SECTORS}.")
    args = d, p, eigenvalue, sector, r_max

    # We bisect on V(0), which is larger than the constant solution 1 - eigenvalue.
    low, high = 1 - eigenvalue, 2 * (1 - eigenvalue)
    while _integrate(high, *args)[1] == -1:
        low, high = high, 2 * high
    while True:
        middle = (low + high) / 2
        solution, side = _integrate(middle, *args)
        if side == 0 or middle in (low, high):
            break
        low, high = (low, middle) if side > 0 else (middle, high)

    phi, chi, integral = solution.y
    return RadialSolution(
        norm=float(integral[-1] ** (1 / p)),
        r=solution.t,
        phi=phi,
        chi=chi,
        potential=(phi**2 + chi**2) ** (1 / (p - 1)),
    )
