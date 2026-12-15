# A Rational Filling of the Round Circle Below the Area of the Hemisphere

**Authors:** Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`), Peiwei Wu  
**Version:** `1.1.0` (December 15, 2026)  
**DOI:** `10.5281/zenodo.25222874` (all versions)

## Abstract

The intrinsic circle $\Gamma$ of length $2\pi$ bounds a finite rational Lipschitz two-chain $T$ in $V = C(\Gamma, \mathbb{R})$ (equipped with the uniform norm, linearly isometrically embeddable into $\ell^\infty$) with inscribed Riemannian mass strictly less than $2\pi$:
$$\partial T = j_\#[[\Gamma]], \qquad \mathbf{M}_{\mathrm{ir}}(T) < 2\pi.$$
This gives a negative answer to Question 1 of Roger Züst (*Calc. Var. Partial Differential Equations* **64** (2025), no. 9, Art. 297, [arXiv:2104.04498](https://arxiv.org/abs/2104.04498)). Retracting by a $1$-Lipschitz map onto the injective hull $E(\Gamma)$ yields rational rectifiable currents $T_\epsilon \in \mathcal{R}_2(E(\Gamma))$ agreeing with the isometric hemisphere $\mathbb{S}^2_+$ on a fixed boundary collar and satisfying $h(\operatorname{spt} T_\epsilon, \mathbb{S}^2_+) = O(\epsilon)$ and $\mathbf{M}_{\mathrm{ir}}(T_\epsilon) \le 2\pi - c\epsilon^2$. In particular:

- No linear calibration or Stokes inequality bounded in absolute value by $\mathbf{M}_{\mathrm{ir}}$ can certify the hemisphere value $2\pi$ for $j_\#[[\Gamma]]$, even locally about $\mathbb{S}^2_+$.
- In Züst's Theorem 1.2, neither $C = 0$ nor an error term of order $o(h^2)$ is possible in general.
- Clearing denominators yields an integral current $I = NT$ such that for every integer $m \ge N$ (including odd $m$), $m j_\#[[\Gamma]]$ admits an integral filling of inscribed Riemannian mass strictly below $2\pi m$.
- Gromov's multiplicity-one Riemannian filling area conjecture remains open.

## Repository Contents

- `main.tex` — LaTeX source of the manuscript.
- `main.pdf` — Compiled PDF of the manuscript.
- `verify.py` — Standalone Python verification script checking the horizontal differential at Gaussian-rational frames, great-circle transport algebra, exact `Fraction` 2-chain boundary cancellation, vertical-disk inscribed Löwner–John ellipses ($6\sqrt{13} - 18 < 4$), high-precision `mpmath` dipole integration and pointwise raw-profile dominance, and the Section 6 cutoff budget at $L_0 = 10^6$.
- `CITATION.cff` — Citation metadata.
- `.zenodo.json` — Zenodo archive metadata.

## Reproducibility

Compile the manuscript:
```bash
tectonic main.tex
```

Run the standalone verification script (requires Python 3 with `numpy`, `scipy`, and `mpmath`):
```bash
python3 verify.py
```

## Author Contributions and Use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
