"""Computations in dimension two, without symmetry.

Usage: python scripts/compute_plane.py
This takes about ten minutes. The results are saved in the folder ``data/``:

- ``spectra.npz``: spectra of Birman-Schwinger operators (Figure 2);
- ``iterations.npz``: iterations of the self-consistent algorithm (Figure 5);
- ``radiality.csv``: comparison with the radial solutions (Appendix B).
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import eigsh

from dirac_keller import (
    PlaneGrid,
    birman_schwinger,
    optimal_potential,
    self_consistent_iterations,
    solve_radial,
)

DATA = Path(__file__).parents[1] / "data"


def compute_spectra(n_eigenvalues=10):
    """Spectra for the potential V(x) = 2 exp(-|x|^2 / 4)."""
    grid = PlaneGrid(n_points=160, half_width=40)
    potential = 2 * np.exp(-(grid.radius() ** 2) / 4)

    def spectrum(eigenvalue, operator, which):
        matrix = birman_schwinger(grid, potential, eigenvalue, operator)
        v0 = np.random.default_rng(0).normal(size=matrix.shape[0]).astype(complex)
        values = eigsh(matrix, n_eigenvalues, which=which, v0=v0)[0]
        return np.sort(values)

    dirac, schrodinger = np.linspace(-0.99, 0.99, 100), np.linspace(-2, -0.01, 60)
    np.savez_compressed(
        DATA / "spectra.npz",
        dirac_eigenvalues=dirac,
        dirac_largest=[spectrum(x, "dirac", "LA") for x in dirac],
        dirac_smallest=[spectrum(x, "dirac", "SA") for x in dirac],
        schrodinger_eigenvalues=schrodinger,
        schrodinger_largest=[spectrum(x, "schrodinger", "LA") for x in schrodinger],
    )
    print("Spectra: done", flush=True)


def random_potential(grid):
    return np.random.default_rng(0).random((grid.n_points, grid.n_points))


def compute_iterations(p=3, eigenvalue=0.5):
    """First iterations, starting from a random potential."""
    grid = PlaneGrid(n_points=160, half_width=14)
    iterates = list(
        islice(
            self_consistent_iterations(grid, p, eigenvalue, random_potential(grid)), 41
        )
    )
    np.savez_compressed(
        DATA / "iterations.npz",
        x=grid.x,
        potentials=np.array([i.potential for i in iterates[:11:2]], dtype=np.float32),
        largest=[i.largest for i in iterates],
        limit=1 / solve_radial(2, p, eigenvalue).norm,
    )
    print("Iterations: done", flush=True)


def distance_to_radial(grid, p, potential, radial):
    """Relative distance in L^p to the radial potential, after a translation."""
    # The potential can be centered between two points of the grid.
    weights = potential**p / np.sum(potential**p)
    center = weights.sum(axis=1) @ grid.x, weights.sum(axis=0) @ grid.x
    profile = CubicSpline(radial.r, np.log(radial.potential))
    radius = np.maximum(grid.radius(center), radial.r[0])
    inside = radius < radial.r[-1]
    exact = np.zeros_like(potential)
    exact[inside] = np.exp(profile(radius[inside]))
    return grid.norm(potential - exact, p) / radial.norm


def compare_with_radial(job):
    """Optimal potential without symmetry, against the radial one."""
    p, eigenvalue = job
    # The potential is concentrated when p is close to 2, and spread when p is large.
    half_width = (3 + 2 * p) / np.sqrt(1 - eigenvalue**2)
    spacing = min(0.5, (p - 2) / 6)
    n_points = 2 * next_fast_len(int(half_width / spacing), real=True)
    grid = PlaneGrid(n_points, half_width)
    start = random_potential(grid)
    state = optimal_potential(grid, p, eigenvalue, start, tol=1e-9)
    radial = solve_radial(2, p, eigenvalue)
    potential = state.potential / state.largest
    distance = distance_to_radial(grid, p, potential, radial)
    norm = 1 / state.largest
    return p, eigenvalue, f"{norm:.8f}", f"{radial.norm:.8f}", f"{distance:.0e}"


def compute_radiality():
    """Compare the optimal potentials with the radial ones."""
    jobs = product((2.5, 3, 4, 6, 8), (-0.9, -0.5, 0, 0.5, 0.9))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(compare_with_radial, jobs))
    with (DATA / "radiality.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["p", "eigenvalue", "norm", "radial_norm", "distance"])
        writer.writerows(rows)
    print("Comparison with the radial solutions: done")


def main():
    DATA.mkdir(exist_ok=True)
    compute_spectra()
    compute_iterations()
    compute_radiality()


if __name__ == "__main__":
    main()
