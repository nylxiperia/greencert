"""Tests for MatsubaraData constructors, Clarabel SDP auditing, and causal projection."""

from __future__ import annotations

import numpy as np
import pytest

from greencert import (
    ContractError,
    DiscreteSpectrum,
    MatsubaraData,
    MomentBox,
    audit_causality,
    certify_causality,
    project_causal,
)
from greencert.coords import build_pick_matrix, pack_greens_series


def _synthetic_two_orbital() -> tuple[np.ndarray, DiscreteSpectrum]:
    freqs = np.array([(2 * k + 1) / 4.0 for k in range(6)], dtype=np.float64)
    positions = np.array([-1.2, -0.7, 0.6, 1.3], dtype=np.float64)
    weights = np.array(
        [
            [[0.30, 0.08 + 0.05j], [0.08 - 0.05j, 0.20]],
            [[0.20, -0.04 + 0.03j], [-0.04 - 0.03j, 0.30]],
            [[0.25, 0.05 - 0.06j], [0.05 + 0.06j, 0.25]],
            [[0.25, -0.09 - 0.02j], [-0.09 + 0.02j, 0.25]],
        ],
        dtype=np.complex128,
    )
    return freqs, DiscreteSpectrum(positions=positions, weights=weights)


def test_clean_scalar_compatible_and_projection() -> None:
    freqs = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    G_true = 0.5 / (1j * freqs - 0.8) + 0.5 / (1j * freqs + 0.8)
    data = MatsubaraData.from_greens(freqs, G_true, std=1e-3)
    res = audit_causality(data, certify=True)
    assert res.status == "compatible"
    assert res.gamma_min < 1e-6
    assert res.gamma_lower is not None and res.gamma_upper is not None
    assert res.gamma_lower == 0.0
    assert res.gamma_upper < 1e-3
    np.testing.assert_allclose(res.projected_G[:, 0, 0], G_true, atol=1e-7)


def test_spike_falsifies_and_localizes_frequency() -> None:
    freqs = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=np.float64)
    G_true = 0.4 / (1j * freqs - 0.9) + 0.6 / (1j * freqs + 0.6)
    G_bad = G_true.copy()
    # Inject a strong non-causal spike at frequency index 3
    G_bad[3] += -1j * 0.08
    data = MatsubaraData.from_greens(freqs, G_bad, std=2e-3)

    res = audit_causality(data, certify=True)
    assert res.status == "falsified"
    assert res.gamma_lower is not None and res.gamma_lower > 1.0
    assert int(np.argmax(res.per_frequency_shift)) == 3

    G_proj = project_causal(data, strict_interior=True)
    assert G_proj.shape == (len(freqs),)
    P_proj = build_pick_matrix(freqs, pack_greens_series(G_proj), dim=1)
    assert float(np.linalg.eigvalsh(P_proj)[0]) > 0.0


def test_positive_tail_hidden_from_pure_pick_caught_by_moments() -> None:
    """Adding positive spectral mass at +-1 is pure-Pick causal, but violates tight M0/M2 box."""
    freqs, spec = _synthetic_two_orbital()
    G_true = spec.evaluate_greens(freqs)
    m0, m1, m2 = spec.evaluate_moments()
    moments = MomentBox.from_matrices(m0, m1, m2, half_width=(2e-4, 1e-3, 4e-3))

    # Add positive mass 0.06 * E_00 split evenly at x = +-1 -> G_00 gets -i * 0.06 * s / (1 + s^2)
    G_contam = G_true.copy()
    G_contam[:, 0, 0] += -1j * 0.06 * freqs / (1.0 + freqs**2)

    data_pure = MatsubaraData.from_greens(freqs, G_contam, std=1e-3)
    data_mom = data_pure.with_moments(moments)

    res_pure = audit_causality(data_pure, certify=True)
    res_mom = audit_causality(data_mom, certify=True)
    assert res_pure.status == "compatible"
    assert res_mom.status == "falsified"
    assert res_mom.gamma_lower is not None and res_mom.gamma_lower > 1.0


def test_exact_zero_width_moments_numerical_vs_certify_contract() -> None:
    freqs, spec = _synthetic_two_orbital()
    G_true = spec.evaluate_greens(freqs)
    m0, m1, m2 = spec.evaluate_moments()
    # Exact sum rule M0 = I (zero half-width), uncertain M1, M2
    moments = MomentBox.from_matrices(m0, m1, m2, half_width=(0.0, 1e-3, 5e-3))
    data = MatsubaraData.from_greens(freqs, G_true, std=1e-3, moments=moments)

    res = audit_causality(data, certify=False)
    assert res.status == "compatible"
    assert res.gamma_min < 1e-5

    with pytest.raises(ContractError, match="strictly positive moment half-widths"):
        certify_causality(data)


def test_from_samples_full_vs_diagonal_and_select_nodes() -> None:
    rng = np.random.default_rng(7)
    freqs = np.array([0.4, 1.2, 2.0, 2.8, 3.6, 4.4], dtype=np.float64)
    G_true = 0.5 / (1j * freqs - 0.7) + 0.5 / (1j * freqs + 0.7)
    # 40 bins > dof=12 -> full covariance valid
    samples = G_true[None, :] + 1e-2 * (
        rng.normal(size=(40, len(freqs))) + 1j * rng.normal(size=(40, len(freqs)))
    )
    data = MatsubaraData.from_samples(freqs, samples, covariance="full")
    res = audit_causality(data, certify=False)
    assert res.status == "compatible"

    sub = data.select_nodes([0, 2, 4])
    assert sub.n_freq == 3
    assert sub.dof == 6

    # Fewer bins than dof -> must fail clearly unless covariance='diagonal'
    with pytest.raises(ContractError, match="requires M >"):
        MatsubaraData.from_samples(freqs, samples[:8], covariance="full")
    data_diag = MatsubaraData.from_samples(freqs, samples[:8], covariance="diagonal")
    assert data_diag.covariance_mode == "bins_diagonal"


def test_select_log_nodes_and_plot_smoke() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from greencert import plot_causality_audit

    freqs = (2 * np.arange(100) + 1) * np.pi / 20.0
    G = 0.5 / (1j * freqs - 0.8) + 0.5 / (1j * freqs + 0.8)
    data = MatsubaraData.from_greens(freqs, G, std=1e-3).select_log_nodes(8)
    assert data.n_freq == 8
    assert data.freqs[0] == pytest.approx(freqs[0])
    res = audit_causality(data, certify=False)
    fig, axes = plot_causality_audit(data, res)
    assert len(axes) == 3
    plt.close(fig)

