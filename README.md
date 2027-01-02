# greencert

[![CI](https://github.com/nylxiperia/greencert/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/greencert/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/greencert.svg)](https://pypi.org/project/greencert/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/greencert/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/greencert/blob/main/LICENSE)

**Certified causality auditing, minimum error-inflation bounds, and causal projection for correlated multi-orbital Matsubara Green's functions in Python** — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

![Real CT-QMC causality audit and projection on SrVO3 and 2D Hubbard](https://raw.githubusercontent.com/nylxiperia/greencert/main/docs/real_qmc_audit.png)

## Why `greencert`?

Before running Maximum Entropy (`ana_cont`, `TRIQS/maxent`) or Nevanlinna/Carathéodory interpolation (`TRIQS/Nevanlinna`, `Green`) on noisy QMC / DMFT / lattice Matsubara data `G(iω_n)` (or dynamical self-energies `Σ(iω_n) - Σ_∞`), two silent failure modes routinely corrupt spectral functions:

1. **Non-causal noise breaks interpolators or produces spurious peaks** — Even genuinely causal CT-QMC data (such as the real SrVO₃ self-energy above, with observed Pick minimum eigenvalue `-9.5e-7`) violates strict Pick positivity due to Monte Carlo noise.
2. **Underestimated error bars, missing off-diagonal covariances, or high-frequency tail drift go undetected** — Regularized fitters like MaxEnt will happily fit inconsistent data into the nominal error ellipsoid, and pure Pick causality is algebraically blind to positive-mass high-frequency contamination or static Hartree shifts unless sum-rule moments `(M_0, M_1, M_2)` are enforced.

`greencert` acts as a **pre-flight causality auditor and causal projector** with three concrete capabilities:

1. **Correlated multi-orbital causality auditing & minimum error-inflation factor `γ_min`** — Solves the exact Mahalanobis distance from your noisy `d × d` Matsubara data `G(iω_n)` (with full correlated covariance `Σ ≻ 0` and optional uncertain sum-rule moment boxes `M_0, M_1, M_2`) to the matrix Herglotz/Pick PSD cone via native `clarabel` (no symmetry, transpose, or real-spectrum assumptions). Returns a three-state verdict (`compatible`, `falsified`, `indeterminate`), independently checked against both primal feasibility and a PSD dual lower bound, plus per-frequency marginal shifts to localize which Matsubara frequencies carry causality tension.
2. **Mahalanobis-closest causal projection (`project_causal`)** — Projects noisy Matsubara data onto the causal Pick (or Pick + sum-rules) cone under your full covariance matrix, with an optional `strict_interior=True` mode returning a Cholesky-verified strictly Pick-positive finite-atom realization within bounded Mahalanobis displacement, ready for `ana_cont`, `TRIQS/maxent`, or `TRIQS/Nevanlinna`.
3. **Zero-float standalone rational certificates (`certify_causality` / `python -O -m greencert.verify_cert`)** — Emits an exact rational dual + primal finite-atom witness certifying a two-sided sandwich `γ_min ∈ [γ_lb, γ_ub]` verifiable using **Python's standard library alone** (`fractions`, `math.isqrt`, `json` — zero `numpy`/`scipy`/`clarabel` imports, `-O`-safe, rejecting float literals, duplicate keys, and malformed containers).

### Where it fits in the analytic continuation ecosystem

| Tool / Method | Primary strength | How `greencert` complements it |
| --- | --- | --- |
| **`ana_cont` / `TRIQS/maxent`** | Regularized spectral reconstruction (`A(ω)` via MaxEnt / Padé) | Run `greencert` **before** continuation to verify joint compatibility of data, correlated covariance, and sum rules `(M_0, M_1, M_2)`, or feed `project_causal(data)` as causally cleaned input |
| **`TRIQS/Nevanlinna` / `Green`** | Noise-free scalar & matrix Nevanlinna / Carathéodory interpolation | Noise-free Pick/Carathéodory fails when `λ_min(P_obs) < 0`; `greencert` certifies whether the violation is within statistical error and returns a Cholesky-verified strictly Pick-positive projection (`strict_interior=True`) |
| **PES (Huang, Gull & Lin, PRB 2023)** | Matrix-valued Frobenius causal projection, pole estimation, and SDP reconstruction | `greencert` targets full correlated Mahalanobis covariance `Σ`, uncertain sum-rule moment boxes `(M_0, M_1, M_2)`, and zero-float rational `γ_min` audit certificates |
| **Fields & Christ (PRD 2026)** | Nevanlinna-Pick error propagation from uncertain scalar/lattice data | `greencert` provides a general multi-orbital matrix Pick + moments SDP in pure Python with explicit finite-atom witnesses and standalone stdlib certificate auditing |

## Installation

```bash
pip install greencert
```

Optional extra for diagnostic plotting (`matplotlib`):

```bash
pip install "greencert[plot]"
```

With `uv` or directly from GitHub source:

```bash
uv add greencert
# or install from source:
pip install "greencert @ git+https://github.com/nylxiperia/greencert.git"
```

## Quickstart

### 1. Audit & causally project Matsubara Green's functions (or self-energies)

```python
import numpy as np
from greencert import MatsubaraData, audit_causality, project_causal

# Fermionic Matsubara frequencies omega_n = (2n + 1) * pi / beta
freqs = (2 * np.arange(12) + 1) * np.pi / 10.0
G_obs = 0.5 / (1j * freqs - 0.8) + 0.5 / (1j * freqs + 0.8)
G_obs[3] -= 0.04j  # inject a localized non-causal glitch

# Build from raw G(i*omega_n) with stds, full covariance, or QMC bins (from_samples)
data = MatsubaraData.from_greens(freqs, G_obs, std=1e-3)

result = audit_causality(data, certify=True)
print(result.status, f"gamma_min in [{result.gamma_lower_str}, {result.gamma_upper_str}]")
print("Most tense frequency index:", int(np.argmax(result.per_frequency_shift)))

# Cholesky-verified strictly Pick-positive causal projection ready for ana_cont / TRIQS/Nevanlinna
G_clean = project_causal(data, strict_interior=True)
```

### 2. Multi-orbital QMC bins (with Hotelling T² calibration) + sum-rule moment boxes

```python
import numpy as np
from greencert import MatsubaraData, MomentBox, audit_causality

# Suppose G_bins has shape (M_bins, N_all, d, d) from independent CT-QMC bins.
# Select N = 8 well-conditioned log-spaced frequencies BEFORE forming the full
# (2*N*d^2 x 2*N*d^2) sample covariance so M_bins > 2*N*d^2.
idx = np.unique(np.round(np.geomspace(1, 200, 8)).astype(int)) - 1
# Uses exact finite-sample Hotelling T^2 calibration by default for independent Gaussian bins!
data = MatsubaraData.from_samples(freqs_all[idx], G_bins[:, idx], covariance="full")

# Attach known canonical & high-frequency sum rules with uncertainty half-widths
moments = MomentBox.from_matrices(
    m0=np.eye(2),
    m1=M1_est,
    m2=M2_est,
    half_width=(1e-3, 5e-3, 2e-2),
)
result = audit_causality(data.with_moments(moments), certify=True)
```

### 3. Zero-float standalone certificate verification (pure Python stdlib)

```python
from greencert import certify_causality

cert = certify_causality(data)
cert.save("audit_cert.json")
```

Verify anywhere with **zero third-party dependencies** (`numpy`, `scipy`, and `clarabel` are never imported — even `from greencert import verify_certificate_file` is pure stdlib):

```bash
python -O -m greencert.verify_cert audit_cert.json
```

## Real CT-QMC Benchmarks (`examples/real_qmc_demo.py`)

Using MIT-licensed CT-QMC datasets redistributed from [`josefkaufmann/ana_cont`](https://github.com/josefkaufmann/ana_cont) (Kaufmann & Held, *Comput. Phys. Commun.* 2023; see `examples/data/LICENSE` and `examples/data/PROVENANCE.md`):

- **SrVO₃ DMFT/CT-QMC self-energy** (`β = 38 eV^-1`, `N = 12` log-spaced frequencies across `n = 0..199`, genuine QMC error bars `siw_err.npy`): raw Pick matrix is indefinite (`λ_min = -9.52e-7`), yet `greencert` certifies compatibility in **0.048 s** with `γ_min ∈ [0.175017558, 0.175017687]` (width `1.29e-7`, verified via pure stdlib) and restores Cholesky-verified strict Pick positivity (`λ_min = +3.45e-15`) with maximum shift `0.693σ`.
- **2D Hubbard model (`U = 2, β = 5`) CT-QMC `G(iω_n)` + sum-rule moment box**: using an assumed diagonal standard error model `std = max(1e-4, 1e-4 * |G|)` (since `giw.npy` ships without per-point error bars) and moment intervals centered on the exact analytical sum rules (`M_0 = 1, M_1 = 0, M_2 = 4t^2 + U^2/4 = 5`) with half-widths `(1e-3, 5e-3, 5e-2)`: clean data certifies `γ_min ∈ [0.000038461, 0.000038889]` (`compatible`); adding a `+1.5%` positive high-frequency normalization drift leaves pure Pick completely blind (`γ_min ∈ [0.000035429, 0.000035924]`), while adding the sum-rule moment box strictly falsifies it with `γ_min ∈ [1.499969980, 1.499970706]`.

Reproduce locally:

```bash
python examples/real_qmc_demo.py
python -O -m greencert.verify_cert examples/srvo3_certified.json
```

## Conditioning, Performance & Scope

Because Cauchy/Pick matrices `P_st = (H_s + H_t^H)/(s + t)` have singular values that decay exponentially on long linearly spaced Matsubara grids (the same phenomenon underlying IR/DLR bases), **select `N ≈ 6–18` log-spaced Matsubara frequencies** via `data.select_log_nodes(N)` rather than passing 50+ consecutive nodes into a float64 SDP.

Measured single-threaded native `clarabel` solve times on log-spaced grids (pure Pick):

| Frequencies `N` | Orbitals `d` | Real DOF `2Nd²` | PSD dim `2Nd` | Solve time |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 1 | 12 | 12 | 0.006 s |
| 6 | 2 | 48 | 24 | 0.075 s |
| 6 | 3 | 108 | 36 | 0.284 s |
| 12 | 1 | 24 | 24 | 0.035 s |
| 12 | 2 | 96 | 48 | 1.46 s |
| 12 | 3 | 216 | 72 | 5.61 s |
| 18 | 1 | 36 | 36 | 0.186 s |
| 18 | 2 | 144 | 72 | 5.54 s |
| 18 | 3 | 324 | 108 | 42.3 s |

With `M_0, M_1, M_2` moment boxes attached, `N = 6–10` well-separated nodes is the float64 conditioning sweet spot (`0.02–2.3 s` for `d = 1–3`).

**Important scope qualifications:**
- **Not a physical spectral reconstructor**: The finite-atom causal witness extracted for upper-bound certification lives on the full real axis `ℝ` and may place tiny spectral weight at large `|x|` to satisfy `M_2`; do **not** interpret the raw witness atoms as a physical spectral function `A(ω)`. Use `greencert` for pre-flight auditing, covariance calibration, and causal projection feeding downstream continuation methods.
- **What falsification proves**: A certified `γ_lb > 1` rigorously refutes the *joint* compatibility of the declared covariance ellipsoid, fermionic Herglotz causality, and chosen moment box. For known Gaussian covariance, a genuine dataset exceeds a 99% `χ²` ellipsoid with probability `≈ 1%`; for finite-sample full covariance estimated from `M` independent Gaussian bins, `from_samples` automatically applies exact Hotelling `T²` calibration (`D(M-1)/(M-D) * F_{D, M-D}`), while `χ²` calibration for diagonal or jackknife covariances is approximate.
- **Moment box preconditions**: Numerical auditing (`certify=False`) supports exact zero-width sum rules (e.g., exact `M_0 = I`) provided the moment box contains a strictly positive-definite Hankel point `[[M_0, M_1], [M_1, M_2]] ≻ 0`. Exact rational certification (`certify=True`) requires strictly positive moment half-widths (typically `>= 1e-8` for smooth extraction) so quantized rational atoms can lie strictly inside every interval.

## CLI (Human & AI-Agent JSON Interface)

```bash
greencert audit instance.json --certify --out-cert cert.json
greencert project instance.json --strict-interior --out projected.json
greencert certify instance.json --out cert.json
greencert verify-cert cert.json
python -O -m greencert.verify_cert cert.json           # pure Python stdlib verification
greencert benchmark --freqs 6 12 --dims 1 2 3
```

## Citation

If you use `greencert` in academic work, please use GitHub's **Cite this repository** button or see [CITATION.cff](https://github.com/nylxiperia/greencert/blob/main/CITATION.cff).

## License

MIT License — see [LICENSE](https://github.com/nylxiperia/greencert/blob/main/LICENSE). Third-party benchmark data under `examples/data/` is redistributed under the upstream MIT license of [`josefkaufmann/ana_cont`](https://github.com/josefkaufmann/ana_cont) (see `examples/data/LICENSE`).
