"""Birman-Schwinger operator in dimension two, without symmetry.

The plane is replaced by a periodic square, and the resolvent of the Dirac operator is
applied in Fourier space. The mass is ``m = 1``.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, eigsh


class PlaneGrid:
    """Uniform grid on the periodic square ``[-half_width, half_width)^2``.

    A spinor is an array of shape ``(2, n_points, n_points)``. The periodic images give
    an error of order ``exp(-2 sqrt(1 - eigenvalue^2) half_width)``, so the square must
    be large when the eigenvalue is close to 1 or -1.
    """

    def __init__(self, n_points: int, half_width: float):
        self.n_points, self.half_width = n_points, half_width
        self.spacing = 2 * half_width / n_points
        self.x = (np.arange(n_points) - n_points // 2) * self.spacing
        k = 2 * np.pi * fft.fftfreq(n_points, self.spacing)
        k_x, k_y = np.meshgrid(k, k, indexing="ij")
        #: Symbol of ``-i d_x - d_y``, the upper right entry of the Dirac operator.
        self.symbol = k_x - 1j * k_y

    @property
    def shape(self) -> tuple[int, int, int]:
        return 2, self.n_points, self.n_points

    def radius(self, center=(0.0, 0.0)) -> np.ndarray:
        """Distance to a point, on the grid."""
        return np.hypot(self.x[:, None] - center[0], self.x - center[1])

    def norm(self, f: np.ndarray, p: float) -> float:
        """Norm in ``L^p`` of a scalar function."""
        return float((np.sum(np.abs(f) ** p) * self.spacing**2) ** (1 / p))

    def resolvent(self, psi: np.ndarray, eigenvalue: float) -> np.ndarray:
        """Apply the resolvent ``(D - eigenvalue)^(-1)`` to a spinor."""
        # It is equal to (D + eigenvalue) (-Laplacian + 1 - eigenvalue^2)^(-1).
        f = fft.fft2(psi)
        f /= np.abs(self.symbol) ** 2 + 1 - eigenvalue**2
        upper = (1 + eigenvalue) * f[0] + self.symbol * f[1]
        lower = np.conj(self.symbol) * f[0] - (1 - eigenvalue) * f[1]
        return fft.ifft2(np.stack([upper, lower]))

    def schrodinger_resolvent(self, psi: np.ndarray, eigenvalue: float) -> np.ndarray:
        """Apply ``(-Laplacian - eigenvalue)^(-1)``, for a negative eigenvalue."""
        return fft.ifft2(fft.fft2(psi) / (np.abs(self.symbol) ** 2 - eigenvalue))


def birman_schwinger(
    grid: PlaneGrid, potential: np.ndarray, eigenvalue: float, operator: str = "dirac"
) -> LinearOperator:
    """Birman-Schwinger operator ``sqrt(V) (D - eigenvalue)^(-1) sqrt(V)`` of (2.3).

    With ``operator="schrodinger"``, the Dirac operator is replaced by ``-Laplacian``.
    """
    if operator == "dirac":
        shape, resolvent = grid.shape, grid.resolvent
    elif operator == "schrodinger":
        shape, resolvent = grid.shape[1:], grid.schrodinger_resolvent
    else:
        raise ValueError("The operator must be 'dirac' or 'schrodinger'.")
    root = np.sqrt(potential)

    def apply(phi):
        return (root * resolvent(root * phi.reshape(shape), eigenvalue)).ravel()

    size = int(np.prod(shape))
    return LinearOperator((size, size), matvec=apply, dtype=complex)


@dataclass(frozen=True)
class Iterate:
    """One step of the self-consistent algorithm.

    Attributes
    ----------
    potential : ndarray
        Potential ``W_k``, with a norm equal to one in ``L^p``.
    largest : float
        Largest eigenvalue ``mu_1`` of its Birman-Schwinger operator. The potential
        ``W_k / largest`` has the norm ``1 / largest``, and ``D - W_k / largest`` has
        the eigenvalue ``eigenvalue``.
    """

    potential: np.ndarray
    largest: float


def self_consistent_iterations(
    grid: PlaneGrid, p: float, eigenvalue: float, potential: np.ndarray
) -> Iterator[Iterate]:
    """Self-consistent algorithm of Appendix B.

    If ``phi_k`` is the normalized eigenvector for the largest eigenvalue of ``W_k``,
    then ``W_(k+1) = |phi_k|^(2/p)``. The largest eigenvalue increases at each step.
    The first potential must not vanish, as the support does not change.
    """
    potential = potential / grid.norm(potential, p)
    # The start of the eigensolver is the last eigenvector, except at the first step.
    phi = np.random.default_rng(0).normal(size=(2, *grid.shape))
    phi = phi[0] + 1j * phi[1]
    while True:
        operator = birman_schwinger(grid, potential, eigenvalue)
        values, vectors = eigsh(operator, k=1, which="LA", v0=phi.ravel(), tol=1e-11)
        yield Iterate(potential, float(values[0]))
        phi = vectors[:, 0].reshape(grid.shape)
        density = np.sum(np.abs(phi) ** 2, axis=0)
        # We move the maximum to the center of the grid.
        shift = grid.n_points // 2 - np.array(
            np.unravel_index(density.argmax(), density.shape)
        )
        phi, density = np.roll(phi, shift, (1, 2)), np.roll(density, shift, (0, 1))
        potential = density ** (1 / p)
        potential /= grid.norm(potential, p)


def optimal_potential(
    grid: PlaneGrid,
    p: float,
    eigenvalue: float,
    potential: np.ndarray,
    *,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> Iterate:
    """Run :func:`self_consistent_iterations` until the largest eigenvalue is stable."""
    previous = -np.inf
    iterations = self_consistent_iterations(grid, p, eigenvalue, potential)
    for _, iterate in zip(range(max_iter), iterations, strict=False):
        if iterate.largest - previous < tol * iterate.largest:
            return iterate
        previous = iterate.largest
    raise RuntimeError(f"No convergence after {max_iter} iterations.")
