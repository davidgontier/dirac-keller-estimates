# Keller estimates for the eigenvalues in the gap of Dirac operators

[![tests](https://github.com/davidgontier/dirac-keller-estimates/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/dirac-keller-estimates/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2210.03091-b31b1b.svg)](https://arxiv.org/abs/2210.03091)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This code computes the best potentials for the lowest eigenvalue of a Dirac operator, in
dimensions one, two and three. The initial code was written by David Gontier in 2022. It
was entirely rewritten by Claude Opus 5.6 in 2026 (see below for the main differences).

It reproduces the figures of the article

> J. Dolbeault, D. Gontier, F. Pizzichillo and H. Van Den Bosch, *Keller and Lieb-Thirring
> estimates of the eigenvalues in the gap of Dirac operators*, Rev. Mat. Iberoam. **40**,
> no. 2, 649-692 (2024).
> [Journal](https://doi.org/10.4171/RMI/1443) ·
> [arXiv](https://arxiv.org/abs/2210.03091)

The numbers of the theorems, equations and figures are those of the journal version.

![Self-consistent algorithm](figures/fig5_iterations.png)

*Self-consistent algorithm in dimension two, for $p = 3$ and $\lambda = 1/2$. We start
from a random potential, and we find a radial one.*

## The problem

Let $D$ be the free Dirac operator in $\mathbb{R}^d$, with mass one. Its spectrum has the
gap $(-1, 1)$. For a potential $V \ge 0$, let $\lambda_D(V)$ be the lowest eigenvalue of
$D - V$ in this gap. We look for the lowest possible value, when the norm of $V$ is given:

$$\Lambda_D(\alpha, p) = \inf \lbrace \lambda_D(V) : \Vert V \Vert_{L^p} = \alpha \rbrace.$$

It decreases from $1$ to $-1$ when $\alpha$ goes from $0$ to a critical value
$\alpha_\star(p)$. The optimal potentials are $V = |\Psi|^{2/(p-1)}$, where the spinor
$\Psi$ solves the nonlinear Dirac equation

$$D \Psi - |\Psi|^{2/(p-1)} \Psi = \lambda \Psi.$$

For $d = 1$, they are explicit (Theorem 1.3). For $d = 2$ and $d = 3$, we compute the
radial solutions. They give upper bounds on $\Lambda_D$ and $\alpha_\star$.

![Dimension two](figures/fig3_dimension_two.png)

*Dimension two. Left: critical norm for two angular sectors, and the explicit bound (5.8).
Right: lowest eigenvalue as a function of the norm of the potential, for $n = 0$.*

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/davidgontier/dirac-keller-estimates.git
cd dirac-keller-estimates
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```python
from dirac_keller import critical_norm, solve_radial

solution = solve_radial(d=2, p=3, eigenvalue=0.5)
solution.norm  # 1.7817932463
solution.potential  # values of V at the points solution.r

solve_radial(d=2, p=3, eigenvalue=-1).norm  # 4.3937756627
critical_norm(d=2, p=3)  # 4.3937756627, formula (5.8)
```

To plot all the figures, from the results stored in `data/`:

```bash
python scripts/plot_figures.py
```

To compute everything again:

```bash
python scripts/compute_radial.py  # Figures 3 and 4, a few minutes
python scripts/compute_plane.py   # Figures 2 and 5, and Appendix B, about ten minutes
```

| File | Content |
|---|---|
| `src/dirac_keller/explicit.py` | explicit formulas |
| `src/dirac_keller/radial.py` | radial solutions, by a shooting method |
| `src/dirac_keller/plane.py` | Birman-Schwinger operator for $d = 2$, without symmetry |
| `scripts/` | computations and figures |
| `tests/` | tests, including the exact results of the article |

## Numerical method

1. **Radial solutions.** The equation is an ordinary differential equation, with one
   unknown: the value of $V$ at the origin. We find it by bisection.
2. **Without symmetry** ($d = 2$). An eigenvalue $\lambda$ of $D - V$ corresponds to the
   eigenvalue $1$ of the Birman-Schwinger operator
   $K_V(\lambda) = \sqrt{V} (D - \lambda)^{-1} \sqrt{V}$. We maximize the largest
   eigenvalue of $K_W(\lambda)$ when $\Vert W \Vert_{L^p} = 1$. If $\phi_k$ is the
   corresponding eigenvector for $W_k$, then we take $W_{k+1} = |\phi_k|^{2/p}$. The
   eigenvalue increases at each step. The operators are applied in Fourier space.

![Birman-Schwinger operators](figures/fig2_birman_schwinger.png)

*Largest (blue) and lowest (red) eigenvalues of Birman-Schwinger operators, for
$V(x) = 2 \exp(-|x|^2/4)$ and $d = 2$.*

## Numerical evidence for the conjectures

These results are numerical: they are not proofs.

**The critical potential is explicit.** The article conjectures that the bound (5.8) is an
equality for $d = 2$ and $d = 3$. The radial solution with $\lambda = -1$ found by our
bisection is the explicit potential $W_p$ of (5.7): the relative difference between the
norms is less than $10^{-10}$, for all the exponents of Figures 3 and 4.

**The optimal potential is radial.** For $d = 2$, we start from a random potential, for $p$
between $2.5$ and $8$ and $\lambda$ between $-0.9$ and $0.9$ (25 cases). We always find the
radial solution with $n = 0$, up to a translation. The relative difference between the
norms is at most about $10^{-6}$. All the values are in
[`data/radiality.csv`](data/radiality.csv).

**The next angular sector is not better.** The solutions with $n = -1$ ($d = 2$) and
$\kappa = -1$ ($d = 3$) have a larger norm. For $d = 2$, $p = 3$, $n = -1$ and
$\lambda = -1$, we also found an explicit solution, which is not in the article:

$$V(r) = \frac{8}{1 + 4 r^2}, \qquad
\Psi(r, \theta) = \frac{8}{(1 + 4 r^2)^2} \binom{-4 r e^{-i \theta}}{i (1 - 4 r^2)}, \qquad
\Vert V \Vert_{L^3}^3 = 64 \pi.$$

## Differences with the figures of the article

The intial code was written in 2022 by David Gontier (which generated the images of the published article). The present code was rewritten in 2026 by Claude Opus 5.6.


**Maxima of the critical norm.** With the formula (5.8), they are at $p \approx 1.317$
($d = 1$), $p \approx 2.649$ ($d = 2$) and $p \approx 3.856$ ($d = 3$).

![Dimension three](figures/fig4_dimension_three.png)

## Citation

If you use this code, please cite the article:

```bibtex
@article{DolbeaultGontierPizzichilloVanDenBosch2024,
  author  = {Dolbeault, Jean and Gontier, David and Pizzichillo, Fabio and Van Den Bosch, Hanne},
  title   = {Keller and {L}ieb--{T}hirring estimates of the eigenvalues in the gap of {D}irac operators},
  journal = {Revista Matem\'atica Iberoamericana},
  volume  = {40},
  number  = {2},
  pages   = {649--692},
  year    = {2024},
  doi     = {10.4171/RMI/1443}
}
```

## License and funding

The code is distributed under the [MIT license](LICENSE). The article was partially
supported by the French National Research Agency (ANR), projects EFI (ANR-17-CE40-0030)
and molQED (ANR-17-CE29-0004). It also received funding from the European Research
Council (ERC) under the European Union's Horizon 2020 research and innovation programme
(grant MDFT 725528), from ANID (Chile), from the MathAmSud project EEQUADDII 20-MATH-04,
and from MCIN/AEI (Spain). The details are in the article.
