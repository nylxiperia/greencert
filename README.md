# greencert

[![CI](https://github.com/nylxiperia/greencert/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/greencert/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/greencert.svg)](https://pypi.org/project/greencert/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/greencert/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/greencert/blob/main/LICENSE)

**Pre-flight causality auditing, minimum error-inflation bounds, and causal projection for correlated multi-orbital Matsubara Green's functions in Python** — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

![Real CT-QMC causality audit and projection on SrVO3 and 2D Hubbard](https://raw.githubusercontent.com/nylxiperia/greencert/main/docs/real_qmc_audit.png)

## Highlights

- **Correlated Multi-Orbital Causality Auditing (`audit_causality`)**: Computes the exact Mahalanobis distance `γ_min` from noisy `d × d` Matsubara data `G(iω_n)` (with full covariance `Σ ≻ 0` and optional sum-rule moment boxes `M_0, M_1, M_2`) to the matrix Herglotz/Pick PSD cone via native `clarabel`. Returns a three-state verdict (`compatible` / `falsified` / `indeterminate`) and per-frequency tension shifts.
- **Strictly Causal Projection (`project_causal`)**: Projects noisy QMC/DMFT data onto the causal Pick (+ sum-rules) cone under full covariance; `strict_interior=True` returns a Cholesky-verified strictly Pick-positive realization ready for `ana_cont`, `TRIQS/maxent`, or `TRIQS/Nevanlinna`.
- **Zero-Float Standalone Rational Certificates (`certify_causality`)**: Emits exact rational dual + primal finite-atom witnesses certifying `γ_min ∈ [γ_lb, γ_ub]`, auditable with **Python's standard library alone** (`python -O -m greencert.verify_cert`).

| Tool / Method | Primary strength | How `greencert` complements it |
| --- | --- | --- |
| **`ana_cont` / `TRIQS/maxent`** | Regularized spectral reconstruction (`A(ω)`) | Pre-flight audit of data, covariance, and sum rules before MaxEnt, or feed `project_causal(data)` |
| **`TRIQS/Nevanlinna` / `Green`** | Noise-free scalar & matrix interpolation | Restores strict Pick positivity (`strict_interior=True`) when Monte Carlo noise breaks interpolation |
| **PES (Huang, Gull & Lin, PRB 2023)** | Matrix Frobenius projection & pole reconstruction | Adds full correlated Mahalanobis covariance `Σ`, sum-rule moment boxes, and rational `γ_min` certificates |
| **Fields & Christ (PRD 2026)** | Uncertain scalar Nevanlinna-Pick bounds | Extends to general multi-orbital matrix Pick + moments SDP with standalone stdlib certificates |

## Installation

```bash
pip install greencert
# Optional diagnostic plotting:
pip install "greencert[plot]"
```

## Quickstart

### 1. Audit & causally project Matsubara data

```python
import numpy as np
from greencert import MatsubaraData, audit_causality, project_causal

freqs = (2 * np.arange(12) + 1) * np.pi / 10.0
G_obs = 0.5 / (1j * freqs - 0.8) + 0.5 / (1j * freqs + 0.8)
G_obs[3] -= 0.04j  # localized non-causal glitch

data = MatsubaraData.from_greens(freqs, G_obs, std=1e-3)
result = audit_causality(data, certify=True)
print(result.status, f"gamma_min in [{result.gamma_lower_str}, {result.gamma_upper_str}]")

# Cholesky-verified strictly Pick-positive projection for downstream continuation
G_clean = project_causal(data, strict_interior=True)
```

### 2. Multi-orbital QMC bins (Hotelling `T²`) + sum-rule moment boxes

```python
import numpy as np
from greencert import MatsubaraData, MomentBox, audit_causality

# Pick N = 8 log-spaced nodes so M_bins > 2*N*d^2; from_samples applies exact Hotelling T^2 calibration
idx = np.unique(np.round(np.geomspace(1, 200, 8)).astype(int)) - 1
data = MatsubaraData.from_samples(freqs_all[idx], G_bins[:, idx], covariance="full")

moments = MomentBox.from_matrices(m0=np.eye(2), m1=M1_est, m2=M2_est, half_width=(1e-3, 5e-3, 2e-2))
result = audit_causality(data.with_moments(moments), certify=True)
```

### 3. Standalone zero-dependency certificate verification

```python
from greencert import certify_causality

certify_causality(data).save("audit_cert.json")
```

```bash
python -O -m greencert.verify_cert audit_cert.json
```

## Real CT-QMC Benchmarks (`examples/real_qmc_demo.py`)

Using MIT-licensed CT-QMC datasets from [`josefkaufmann/ana_cont`](https://github.com/josefkaufmann/ana_cont) (see `examples/data/PROVENANCE.md`):

| Dataset | Setup | Verdict & Certified `γ_min` | Key Takeaway |
| --- | --- | --- | --- |
| **SrVO₃ self-energy** (`β = 38`, `N = 12`) | Genuine QMC error bars; raw `λ_min(P) = -9.52e-7` | `compatible`: `[0.175017558, 0.175017687]` (**0.048 s**) | Projection restores strict Pick positivity (`λ_min = +3.45e-15`, max shift `0.693σ`) |
| **2D Hubbard `G(iω_n)`** (`U = 2, β = 5`) | Diagonal `std` + analytical `(M_0, M_1, M_2)` box | Clean: `compatible` (`~3.85e-5`); `+1.5%` tail drift: `falsified` (`[1.49997, 1.49997]`) | Pure Pick is blind to `+1.5%` positive high-frequency drift; sum-rule moments catch it |

```bash
python examples/real_qmc_demo.py
python -O -m greencert.verify_cert examples/srvo3_certified.json
```

## Performance & Scope

Select **`N ≈ 6–18` log-spaced Matsubara frequencies** via `data.select_log_nodes(N)` to preserve Cauchy/Pick conditioning (single-threaded Clarabel, pure Pick):

| `N` | `d = 1` | `d = 2` | `d = 3` |
| ---: | ---: | ---: | ---: |
| 6 | 0.006 s | 0.075 s | 0.284 s |
| 12 | 0.035 s | 1.46 s | 5.61 s |
| 18 | 0.186 s | 5.54 s | 42.3 s |

With `(M_0, M_1, M_2)` moment boxes, `N = 6–10` nodes is the conditioning sweet spot (`0.02–2.3 s` for `d = 1–3`).

*Scope notes*:
- `greencert` is a **pre-flight auditor and causal projector**, not a physical spectral reconstructor — do not interpret finite-atom certificate witnesses as physical `A(ω)`.
- A certified `γ_lb > 1` refutes the *joint* compatibility of the covariance ellipsoid, Herglotz causality, and moment box.
- Exact rational certification (`certify=True`) requires strictly positive moment half-widths (typically `>= 1e-8`); numerical auditing (`certify=False`) supports exact zero-width sum rules when the box contains a strictly PD Hankel point.

## CLI

```bash
greencert audit instance.json --certify --out-cert cert.json
greencert project instance.json --strict-interior --out projected.json
greencert certify instance.json --out cert.json
python -O -m greencert.verify_cert cert.json
greencert benchmark --freqs 6 12 --dims 1 2 3
```

## Citation

If you use `greencert` in academic work, please use GitHub's **Cite this repository** button or see [CITATION.cff](https://github.com/nylxiperia/greencert/blob/main/CITATION.cff).

## License

MIT License — see [LICENSE](https://github.com/nylxiperia/greencert/blob/main/LICENSE). Third-party benchmark data under `examples/data/` is redistributed under the upstream MIT license of [`josefkaufmann/ana_cont`](https://github.com/josefkaufmann/ana_cont) (see `examples/data/LICENSE`).
