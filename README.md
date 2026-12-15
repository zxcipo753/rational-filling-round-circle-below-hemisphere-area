# Rational Fillings of Round Spheres Below Hemisphere Volume in All Dimensions

[Qian Peng](https://orcid.org/0009-0009-2486-2485) (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)

**Version 2.1.0** · December 15, 2026 · [DOI 10.5281/zenodo.25222874](https://doi.org/10.5281/zenodo.25222874) (all versions)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff)

## Rational fillings in every dimension

For every $n\ge 2$, the intrinsic unit sphere $\mathbb S^{n-1}$ bounds a finite rational Lipschitz $n$-chain $T_n$ of mass strictly below the volume $W_n$ of the round hemisphere. In $V_n=C(\mathbb S^{n-1},\mathbb R)$ with the uniform norm, the boundary embedding is $j_n(x)(y)=\pi/2-d(x,y)$. For every sufficiently small $\epsilon>0$ the same chain satisfies

$$
\partial T_n=(j_n)_\# [\![\mathbb S^{n-1}]\!],\qquad
\frac{\mathbf M_\bullet(T_n)}{W_n}\le
\frac{\mathbf M_{\mathrm{ir}}(T_n)}{W_n}\le 1-0.362\,\epsilon^2.
$$

The bound holds simultaneously for inscribed Riemannian, Busemann–Hausdorff (BH) and Holmes–Thompson volume (HT), Gromov mass$^*$ (Benson or Ambrosio–Kirchheim) and ordinary Gromov mass (FF), defined intrinsically on the tangent space. The support lies within $C\epsilon$ of the hemisphere, with $C$ and the range of $\epsilon$ independent of $n$. The estimates also hold in the injective hull of the sphere and in $\ell^\infty$.

The construction starts with weighted sheets over annuli in the hemisphere. Joining disks allow the angular slope to change from one annulus to the next. For HT and BH area, averaging the horizontal derivatives gives an additional second-order saving of $8\ln 2-4$ before cutoff errors. The resulting upper bound on normalized mass is $1-1.540\,\epsilon^2$ with a round estimate for the joining disks and $1-1.907\,\epsilon^2$ with the sharper ellipse estimate.

Spherical suspension carries both bounds to all $n\ge2$. The normalized rational filling volume is nonincreasing with dimension for the inscribed Riemannian, BH and HT masses. A regular hexagon shows why the corresponding product estimate fails for mass$^*$. The simultaneous bound for all five masses follows by comparison with inscribed Riemannian mass after suspension.

## Consequences

- **Züst’s 2025 [Question 1](https://doi.org/10.1007/s00526-025-03133-z)** has a negative answer. In dimension two the real rectifiable fillings in the injective hull agree with the hemisphere on a fixed rim collar. Their area deficit is at least $\pi\epsilon^2/2$ at directed distance $0<h\le C\epsilon$. This rules out zero error and an error of order $o(h^2)$ in Theorem 1.2. The $Ch^2$ endpoint remains open.
- **Züst’s October 2026 [Question 1.1](https://arxiv.org/abs/2610.29593)** also has a negative answer. Evaluating one circle filling at the sampled coordinates gives $\operatorname{Fill}(S_k)\le 2\pi-\delta$ for a single $\delta>0$ and every $k\ge2$. Lower bounds from polygonal calibrations for the unrestricted filling problem therefore cannot approach $2\pi$.
- In every dimension and for each mass, a boundary-dependent linear calibration cannot certify the hemisphere value, even locally. Clearing denominators gives integral fillings of mass below $mW_n$ for every sufficiently large integer $m$, including odd $m$.

Gromov’s multiplicity-one Riemannian filling area conjecture remains open.

## Reproducibility

Build the manuscript with Tectonic and run the standalone checks with Python 3, NumPy, SciPy and mpmath.

~~~sh
tectonic --print main.tex
python3 -W error -B verify.py
~~~

- **Exact arithmetic** checks the differential at Gaussian-rational frames, transport, phase matching, cancellation on sample chains, finite John ellipses, the hexagon determinants and the three strict saving thresholds at $L_0=10^6$.
- **High-precision calculations** test the dipole integral, corrected raw profiles, cutoff budget and horizontal integral. The script uses 50-digit arithmetic for the suspension volume identities ($3\le n\le30$), the stereographic integral ($3\le n\le8$) and the singular speed ratio ($3\le n\le6$).
- **NumPy floating-point tests** check orientation and boundary for the direct suspension in dimensions $3\le n\le8$.
- **Numerical geometry** compares the five densities on canonical and randomly sampled symmetric polytopes in dimensions two and three. FFT differentiation tests both horizontal area coefficients with a nonzero correction $q_a$.

The uniform estimates, the construction of finite chains and the results in arbitrary dimension are proved analytically.

## Author Contributions and Use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
