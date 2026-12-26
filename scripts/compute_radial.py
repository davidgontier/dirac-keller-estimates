"""Compute the radial solutions for Figures 3 and 4.

Usage: python scripts/compute_radial.py
This takes a few minutes. The results are saved in ``data/radial.npz``.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from dirac_keller import solve_radial
from dirac_keller.radial import SECTORS

OUTPUT = Path(__file__).parents[1] / "data" / "radial.npz"

# Exponents for the critical norms, and for the curves of the eigenvalue.
CRITICAL_EXPONENTS = {2: np.linspace(2.1, 9, 24), 3: np.linspace(3.1, 10, 24)}
CURVE_EXPONENTS = {
    2: (2.1, 2.4, 2.6, 3, 3.5, 4, 5, 6),
    3: (3.1, 3.4, 3.8, 4, 5, 6, 7, 8),
}
# More points close to 1, where the curves are not smooth.
EIGENVALUES = 1 - 2 * np.linspace(0.02, 1, 33) ** 2


def norm(job):
    return solve_radial(*job).norm


def main():
    results = {"eigenvalues": EIGENVALUES}
    with ProcessPoolExecutor() as pool:
        for d in (2, 3):
            exponents = CRITICAL_EXPONENTS[d]
            results[f"critical_exponents_{d}d"] = exponents
            for sector in SECTORS:
                jobs = [(d, p, -1.0, sector) for p in exponents]
                norms = np.array(list(pool.map(norm, jobs)))
                results[f"critical_norms_{sector}_{d}d"] = norms
            exponents = CURVE_EXPONENTS[d]
            results[f"exponents_{d}d"] = exponents
            norms = np.array(
                list(pool.map(norm, product([d], exponents, EIGENVALUES), chunksize=8))
            )
            results[f"norms_{d}d"] = norms.reshape(len(exponents), -1)
            print(f"Dimension {d}: done", flush=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT, **results)
    print(f"Saved in {OUTPUT}")


if __name__ == "__main__":
    main()
