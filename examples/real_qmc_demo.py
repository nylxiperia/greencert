"""Reproducible real CT-QMC causality audit and projection demo.

Uses MIT-licensed DMFT/CT-QMC Matsubara datasets redistributed verbatim from
josefkaufmann/ana_cont (Kaufmann & Held, Comput. Phys. Commun. 282, 108519, 2023;
see examples/data/LICENSE and examples/data/PROVENANCE.md):
  1. SrVO3 dynamical self-energy Sigma(i*omega_n) - Sigma_inf at beta = 38 eV^-1
     with genuine QMC statistical error bars (siw_err.npy).
  2. 2D square-lattice Hubbard model (U = 2, beta = 5, half-filling) Green's function
     G(i*omega_n) audited under an assumed synthetic standard error model
     std = max(1e-4, 1e-4 * |G|) and moment intervals centered on exact analytical
     sum rules (M0 = 1, M1 = 0, M2 = 4 t^2 + U^2 / 4 = 5) with half-widths
     (1e-3, 5e-3, 5e-2).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor

from greencert import (
    MatsubaraData,
    MomentBox,
    audit_causality,
    project_causal,
    verify_certificate,
)
from greencert.coords import build_pick_matrix, pack_greens_series

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "examples" / "data"
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _outward_4dp(lo: float, hi: float) -> tuple[str, str]:
    lo_s = f"{math.floor(lo * 10_000.0) / 10_000.0:.4f}"
    hi_s = f"{math.ceil(hi * 10_000.0) / 10_000.0:.4f}"
    return lo_s, hi_s


def run_demo() -> None:
    # ------------------------------------------------------------------
    # 1. SrVO3 real DMFT/CT-QMC self-energy (beta = 38 eV^-1)
    # ------------------------------------------------------------------
    beta_svo = float(np.load(DATA_DIR / "svo" / "beta.npy")[0])
    hartree_svo = float(np.load(DATA_DIR / "svo" / "hartree.npy"))
    siw_svo = np.load(DATA_DIR / "svo" / "siw.npy") - hartree_svo
    err_svo = np.load(DATA_DIR / "svo" / "siw_err.npy")
    iw_svo = (2 * np.arange(len(siw_svo)) + 1) * np.pi / beta_svo

    svo_data = MatsubaraData.from_greens(iw_svo[:200], siw_svo[:200], std=err_svo[:200]).select_log_nodes(12)
    svo_res = audit_causality(svo_data, certify=True)
    assert svo_res.certificate is not None
    svo_ver = verify_certificate(svo_res.certificate)
    svo_proj = project_causal(svo_data, strict_interior=True)
    y_svo_proj = pack_greens_series(svo_proj)
    svo_proj_shifts = svo_data.per_frequency_marginal_distance(y_svo_proj)
    P_svo_proj = build_pick_matrix(svo_data.freqs, y_svo_proj, dim=1)
    cho_factor(P_svo_proj, lower=True)  # verify strict Cholesky positivity
    svo_proj_min_eig = float(np.linalg.eigvalsh(P_svo_proj)[0])

    print("=== 1. Real SrVO3 DMFT/CT-QMC Self-Energy (beta = 38 eV^-1, N = 12 log-spaced) ===")
    print(f"  Raw Pick min eigenvalue      : {svo_res.pick_min_eigenvalue_observed:.3e} (indefinite -> noise-free Nevanlinna fails)")
    print(f"  Certified gamma_min          : [{svo_ver['gamma_lower']}, {svo_ver['gamma_upper']}] ({svo_res.status})")
    print(f"  Max marginal shift           : {svo_proj_shifts.max():.3f} sigma")
    print(f"  Strict-interior proj min eig : {svo_proj_min_eig:.3e} (Cholesky verified > 0)")
    print(f"  Solve time                   : {svo_res.solve_sec:.3f} s")

    # ------------------------------------------------------------------
    # 2. Real 2D Hubbard (U=2, beta=5) CT-QMC G(iw) + moment intervals
    # ------------------------------------------------------------------
    giw_hub = np.load(DATA_DIR / "square_U2_b5" / "giw.npy")
    iw_hub = (2 * np.arange(len(giw_hub)) + 1) * np.pi / 5.0
    # Assumed synthetic diagonal standard error (giw.npy ships without per-point error bars)
    err_hub = np.maximum(1e-4, 1e-4 * np.abs(giw_hub))

    # Moment intervals centered on exact analytical sum rules (M0=1, M1=0, M2=4t^2+U^2/4=5)
    hub_moments = MomentBox.from_matrices(1.0, 0.0, 5.0, half_width=(1e-3, 5e-3, 5e-2))

    hub_clean = MatsubaraData.from_greens(iw_hub[:200], giw_hub[:200], std=err_hub[:200]).select_log_nodes(10)
    res_clean_pure = audit_causality(hub_clean, certify=True)
    res_clean_mom = audit_causality(hub_clean.with_moments(hub_moments), certify=True)

    # Inject +1.5% positive spectral tail drift (undetectable by pure Pick, caught by sum rules)
    giw_drift = giw_hub[:200] - 1j * 0.015 * iw_hub[:200] / (1.0 + iw_hub[:200] ** 2)
    hub_drift = MatsubaraData.from_greens(iw_hub[:200], giw_drift, std=err_hub[:200]).select_log_nodes(10)
    res_drift_pure = audit_causality(hub_drift, certify=True)
    res_drift_mom = audit_causality(hub_drift.with_moments(hub_moments), certify=True)

    print("\n=== 2. Real 2D Hubbard CT-QMC G(iw) (U=2, beta=5, N=10; synthetic std=max(1e-4, 1e-4|G|), hw=(1e-3,5e-3,5e-2)) ===")
    print(f"  Clean data   | pure Pick : [{res_clean_pure.gamma_lower_str}, {res_clean_pure.gamma_upper_str}] ({res_clean_pure.status})")
    print(f"  Clean data   | +sum rules: [{res_clean_mom.gamma_lower_str}, {res_clean_mom.gamma_upper_str}] ({res_clean_mom.status})")
    print(f"  +1.5% drift  | pure Pick : [{res_drift_pure.gamma_lower_str}, {res_drift_pure.gamma_upper_str}] ({res_drift_pure.status} -- blind!)")
    print(f"  +1.5% drift  | +sum rules: [{res_drift_mom.gamma_lower_str}, {res_drift_mom.gamma_upper_str}] ({res_drift_mom.status} -- caught!)")

    cert_out = ROOT / "examples" / "srvo3_certified.json"
    cert_out.write_text(json.dumps(svo_res.certificate, separators=(",", ":")), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Publication-quality 3-panel summary figure (strict outward bounds)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), constrained_layout=True)

    # Panel A: SrVO3 observed vs strict-interior causal projection
    ax = axes[0]
    ax.plot(svo_data.freqs, -svo_data.greens[:, 0, 0].imag, "o-", color="#2B59C3", lw=1.7, ms=5.5, label="Raw CT-QMC")
    ax.plot(svo_data.freqs, -svo_proj.imag, "s--", color="#E07A5F", lw=1.5, ms=4.5, label="Causal projection")
    ax.set_xscale("log")
    ax.set_xlabel(r"Matsubara frequency $\omega_n$ (eV)")
    ax.set_ylabel(r"$-\mathrm{Im}\,[\Sigma(i\omega_n) - \Sigma_\infty]$ (eV)")
    ax.set_title(r"A. $\mathrm{SrVO}_3$ CT-QMC ($\beta=38$): Raw vs Projected")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(frameon=False, fontsize=9)
    assert svo_res.gamma_lower is not None and svo_res.gamma_upper is not None
    svo_lo_4, svo_hi_4 = _outward_4dp(svo_res.gamma_lower, svo_res.gamma_upper)
    ax.text(
        0.50,
        0.05,
        f"Obs Pick $\\lambda_{{\\min}}$ = {svo_res.pick_min_eigenvalue_observed:.1e}\n"
        f"Certified $\\gamma_{{\\min}} \\in [{svo_lo_4}, {svo_hi_4}]$",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CBD5E1"),
    )

    # Panel B: Per-frequency marginal shift on SrVO3
    ax = axes[1]
    x_pos = np.arange(svo_data.n_freq)
    ax.bar(x_pos, svo_proj_shifts, color="#3D5A80", alpha=0.9, width=0.68)
    ax.axhline(1.0, color="#98C1D9", ls="--", lw=1.2, label=r"$1\sigma$ marginal shift")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{w:.2g}" for w in svo_data.freqs], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel(r"$\omega_n$ (eV)")
    ax.set_ylabel(r"Marginal shift $\sqrt{\Delta g_k^\top \Sigma_{kk}^{-1} \Delta g_k}$")
    ax.set_title(r"B. $\mathrm{SrVO}_3$ Per-Frequency Projection Shift")
    ax.grid(True, axis="y", alpha=0.22)
    ax.set_ylim(0.0, 1.16)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # Panel C: Hubbard G(iw) certified upper/lower bounds under +1.5% drift
    ax = axes[2]
    results_c = [res_clean_pure, res_clean_mom, res_drift_pure, res_drift_mom]
    labels = ["Clean\n(Pure Pick)", "Clean\n(+Sum Rules)", "+1.5% Drift\n(Pure Pick)", "+1.5% Drift\n(+Sum Rules)"]
    # Plot certified upper bound for compatible bars and certified lower bound for falsified bar
    vals = [
        float(r.gamma_lower if r.status == "falsified" else r.gamma_upper)
        for r in results_c
    ]
    colors = ["#2A9D8F", "#2A9D8F", "#E9C46A", "#C1121F"]
    bars = ax.bar(np.arange(len(labels)), vals, color=colors, alpha=0.92, width=0.58)
    ax.axhline(1.0, color="#222222", ls="--", lw=1.3, label=r"Rejection boundary $\gamma = 1$")
    for bar, r in zip(bars, results_c, strict=True):
        if r.status == "falsified":
            assert r.gamma_lower is not None
            lbl = f"≥ {math.floor(r.gamma_lower * 1000.0) / 1000.0:.3f}"
            h_v = r.gamma_lower
        else:
            assert r.gamma_upper is not None
            lbl = f"≤ {math.ceil(r.gamma_upper * 10000.0) / 10000.0:.4f}"
            h_v = r.gamma_upper
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h_v + 0.04,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.85)
    ax.set_ylabel(r"Certified error-inflation bound $\gamma_{\min}$")
    ax.set_title(r"C. 2D Hubbard ($U=2,\beta=5$): Sum Rules")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    fig.suptitle(
        "greencert on Real CT-QMC Data (Kaufmann & Held, ana_cont MIT Benchmarks)",
        fontsize=12,
        fontweight="bold",
    )
    out_png = DOCS_DIR / "real_qmc_audit.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == "__main__":
    run_demo()
