"""Reproduce the figures of the article in the folder ``figures/``.

Usage: python scripts/plot_figures.py
The data are read in ``data/``. See ``compute_radial.py`` and ``compute_plane.py``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dirac_keller import critical_norm, norm_1d

ROOT = Path(__file__).parents[1]

INK, MUTED = "#191919", "#666666"
BLUE, RED = "#257de0", "#dc3c3d"
BLUES = LinearSegmentedColormap.from_list("blues", ["#8fbdf2", "#0e3d7e"])

STYLE = {
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlesize": 10,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 1.8,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def save(figure, name):
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(f"Saved {path.relative_to(ROOT)}")


def keller_axes(title, exponents):
    """One panel for the critical norm, and two panels for the eigenvalue."""
    figure = plt.figure(figsize=(10, 4.4), layout="constrained")
    axes = figure.subplot_mosaic([["left", "small", "large"]], width_ratios=(1.3, 1, 1))
    axes["left"].set(xlabel="$p$", ylabel=r"$\alpha_\star(p)$", title=title)
    p_max = max(exponents[0])
    signs = {"small": rf"$p \leq {p_max}$", "large": rf"$p > {p_max}$"}
    for name, label in signs.items():
        axes[name].axhline(-1, color=MUTED, linestyle=":", linewidth=1)
        axes[name].set(xlabel=r"$\alpha$", ylim=(-1.05, 1.05), title=label)
    axes["small"].set_ylabel(r"$\Lambda_D(\alpha, p)$")
    return figure, axes


def plot_eigenvalues(ax, exponents, norms, eigenvalues):
    """Curves of the eigenvalue, for increasing eigenvalues."""
    colors = BLUES(np.linspace(0, 1, len(exponents)))
    for p, values, color in zip(exponents, norms, colors, strict=True):
        # The norm is zero when the eigenvalue is one.
        ax.plot([*values, 0], [*eigenvalues, 1], color=color, label=f"$p = {p:g}$")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(0, None)


def figure_1():
    """Dimension one: explicit formulas of Theorem 1.3."""
    exponents = (1.1, 1.2, 1.3), (1.4, 1.5, 2, 3, 4)
    figure, axes = keller_axes("$d = 1$", exponents)
    p = np.concatenate([1 + np.geomspace(1e-6, 0.5, 200), np.linspace(1.51, 8, 200)])
    norms = [critical_norm(1, q) for q in p]
    axes["left"].plot(p, norms, color=BLUE)
    axes["left"].plot(1, np.pi, "o", color=INK, markersize=5)
    axes["left"].annotate(r"$\pi$", (1.25, np.pi), va="center", color=INK)
    eigenvalues = np.linspace(-1, 0.9999, 400)
    for name, group in zip(("small", "large"), exponents, strict=True):
        norms = [[norm_1d(q, x) for x in eigenvalues] for q in group]
        plot_eigenvalues(axes[name], group, norms, eigenvalues)
    save(figure, "fig1_dimension_one")


def figure_2():
    """Spectra of Birman-Schwinger operators."""
    data = np.load(ROOT / "data" / "spectra.npz")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    dirac, schrodinger = data["dirac_eigenvalues"], data["schrodinger_eigenvalues"]
    axes[0].plot(dirac, data["dirac_largest"], color=BLUE, linewidth=1.4)
    axes[0].plot(dirac, data["dirac_smallest"], color=RED, linewidth=1.4)
    axes[1].plot(schrodinger, data["schrodinger_largest"], color=BLUE, linewidth=1.4)
    for ax, title in zip(axes, ("Dirac", "Schrödinger"), strict=True):
        ax.axhline(1, color=INK, linewidth=1)
        ax.axhline(0, color=MUTED, linestyle=":", linewidth=1)
        ax.set(xlabel=r"$\lambda$", ylim=(-2, 2), title=title)
    axes[0].set_xticks([-1, -0.5, 0, 0.5, 1])
    axes[1].set_xticks([-2, -1.5, -1, -0.5, 0])
    axes[0].set_ylabel(r"Eigenvalues of $K_V(\lambda)$")
    save(figure, "fig2_birman_schwinger")


def figure_radial(d, n_small=3):
    """Figures 3 and 4: radial solutions for d = 2 and d = 3."""
    data = np.load(ROOT / "data" / "radial.npz")
    exponents, norms = data[f"exponents_{d}d"], data[f"norms_{d}d"][:, ::-1]
    eigenvalues = data["eigenvalues"][::-1]
    groups = exponents[:n_small], exponents[n_small:]
    figure, axes = keller_axes(f"$d = {d}$", groups)

    left = axes["left"]
    p = data[f"critical_exponents_{d}d"]
    fine = np.linspace(p[0], p[-1], 300)
    left.plot(fine, [critical_norm(d, q) for q in fine], color=BLUE, label="(5.8)")
    # In dimensions two and three, the sectors have different names.
    upper, lower = {2: ("n = 0", "n = -1"), 3: (r"\kappa = 1", r"\kappa = -1")}[d]
    upper_norms = data[f"critical_norms_upper_{d}d"]
    left.plot(p, upper_norms, "o", color=INK, markersize=3.5, label=f"${upper}$")
    lower_norms = data[f"critical_norms_lower_{d}d"]
    left.plot(p, lower_norms, "o", color=RED, markersize=3.5, label=f"${lower}$")
    left.legend()

    plot_eigenvalues(axes["small"], groups[0], norms[:n_small], eigenvalues)
    plot_eigenvalues(axes["large"], groups[1], norms[n_small:], eigenvalues)
    save(figure, f"fig{d + 1}_dimension_{'two' if d == 2 else 'three'}")


def figure_5():
    """Iterations of the self-consistent algorithm."""
    data = np.load(ROOT / "data" / "iterations.npz")
    x, potentials = data["x"], data["potentials"]
    inside = np.abs(x) <= 6
    extent = 2 * (x[inside][0], x[inside][-1])
    figure, axes = plt.subplots(2, 3, figsize=(7.5, 5.2), layout="constrained")
    scale = potentials.max()
    for i, ax in enumerate(axes.flat):
        potential = potentials[i][np.ix_(inside, inside)]
        image = ax.imshow(
            potential.T, extent=extent, origin="lower", cmap="Blues", vmin=0, vmax=scale
        )
        ax.set(xticks=[-5, 0, 5], yticks=[-5, 0, 5], title=f"Iteration {2 * i}")
    figure.colorbar(image, ax=axes, shrink=0.7, label="$W_k$")
    save(figure, "fig5_iterations")


def main():
    plt.rcParams.update(STYLE)
    figure_1()
    figure_2()
    figure_radial(2)
    figure_radial(3)
    figure_5()


if __name__ == "__main__":
    main()
