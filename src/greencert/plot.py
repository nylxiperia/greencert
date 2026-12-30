"""Optional diagnostic plots for greencert (requires greencert[plot] / matplotlib)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .domain import CausalAuditResult, MatsubaraData


def plot_causality_audit(
    data: MatsubaraData,
    result: CausalAuditResult,
    *,
    orbital: tuple[int, int] = (0, 0),
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot observed vs causally projected G(i*omega_n) and per-frequency Mahalanobis shifts.

    Requires ``matplotlib`` (``pip install 'greencert[plot]'``).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting. Install with `pip install 'greencert[plot]'`."
        ) from exc

    i, j = orbital
    freqs = data.freqs
    G_obs = data.greens[:, i, j]
    G_proj = result.projected_G[:, i, j]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(freqs, -G_obs.imag, "o-", label="Observed", color="#335C67", markersize=5, lw=1.6)
    ax.plot(freqs, -G_proj.imag, "s--", label="Causal projection", color="#E09F3E", markersize=4.5, lw=1.5)
    ax.set_xlabel(r"$\omega_n$")
    ax.set_ylabel(rf"$-\mathrm{{Im}}\,G_{{{i}{j}}}(i\omega_n)$")
    ax.set_title("Imaginary part")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(freqs, G_obs.real, "o-", label="Observed", color="#335C67", markersize=5, lw=1.6)
    ax.plot(freqs, G_proj.real, "s--", label="Causal projection", color="#E09F3E", markersize=4.5, lw=1.5)
    ax.set_xlabel(r"$\omega_n$")
    ax.set_ylabel(rf"$\mathrm{{Re}}\,G_{{{i}{j}}}(i\omega_n)$")
    ax.set_title("Real part")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[2]
    colors = ["#9E2A2B" if v > 2.0 else "#540B0E" if v > 1.0 else "#335C67" for v in result.per_frequency_shift]
    ax.bar(np.arange(len(freqs)), result.per_frequency_shift, color=colors, alpha=0.88)
    ax.set_xticks(np.arange(len(freqs)))
    ax.set_xticklabels([f"{w:.2g}" for w in freqs], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel(r"$\omega_n$")
    ax.set_ylabel(r"Marginal shift $\sqrt{\Delta g_k^\top \Sigma_{kk}^{-1} \Delta g_k}$")
    ax.set_title("Per-frequency causality tension")
    ax.grid(True, axis="y", alpha=0.25)

    if result.gamma_lower_str is not None and result.gamma_upper_str is not None:
        gamma_str = f"certified γ_min ∈ [{result.gamma_lower_str}, {result.gamma_upper_str}]"
    else:
        gamma_str = f"γ_min = {result.gamma_min:.6f}"
    default_title = f"greencert audit — status: {result.status.upper()} | {gamma_str}"
    fig.suptitle(title or default_title, fontsize=11.5, fontweight="bold")
    return fig, axes
