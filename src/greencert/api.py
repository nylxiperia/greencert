"""High-level public API for greencert."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky

from .coords import (
    build_pick_matrix,
    pack_H_series,
    pack_hermitian,
    unpack_greens_series,
    unpack_H_series,
    unpack_hermitian,
)
from .domain import AuditStatus, CausalAuditResult, DiscreteSpectrum, MatsubaraData
from .exceptions import ContractError, SolverFailedError
from .sdp_clarabel import (
    RawSDPSolution,
    exact_dual_lower_bound,
    realize_strictly_feasible_spectrum,
    solve_pick_sdp,
)
from .verify_cert import (
    GRID,
    format_ticks,
    verify_certificate_dict,
    verify_certificate_file,
)


def _float_to_rational_str(val: float) -> str:
    """Convert a finite float to an exact decimal-string rational representation."""
    return str(Fraction(repr(float(val))))


def _ticks_to_outward_floats(lo_tick: int, hi_tick: int) -> tuple[float, float]:
    """Convert exact rational ticks/GRID to binary floats with guaranteed outward rounding."""
    lo_q = Fraction(lo_tick, GRID)
    lo_f = float(lo_q)
    if Fraction(lo_f) > lo_q:
        lo_f = math.nextafter(lo_f, -math.inf)
    hi_q = Fraction(hi_tick, GRID)
    hi_f = float(hi_q)
    if Fraction(hi_f) < hi_q:
        hi_f = math.nextafter(hi_f, math.inf)
    return lo_f, hi_f


def _spectrum_from_rational_atoms(rat_atoms: list[list[str]], dim: int) -> DiscreteSpectrum:
    """Reconstruct a DiscreteSpectrum directly from verified exact rational atom rows."""
    positions = np.empty(len(rat_atoms), dtype=np.float64)
    weights = np.empty((len(rat_atoms), dim, dim), dtype=np.complex128)
    for k, row in enumerate(rat_atoms):
        positions[k] = float(Fraction(row[0]))
        w_vec = np.array([float(Fraction(v)) for v in row[1:]], dtype=np.float64)
        weights[k] = unpack_hermitian(w_vec, dim)
    return DiscreteSpectrum(positions=positions, weights=weights)


def _instance_to_rational_dict(data: MatsubaraData) -> dict[str, Any]:
    """Serialize a MatsubaraData object into the strict canonical rational JSON schema."""
    rat_src = data.get_rational_source()
    if rat_src is not None:
        return rat_src
    out: dict[str, Any] = {
        "dim": int(data.dim),
        "freq": [_float_to_rational_str(float(s)) for s in data.freqs],
        "y": [_float_to_rational_str(float(v)) for v in data.y],
        "cov": [
            [_float_to_rational_str(float(data.cov[i, j])) for j in range(data.dof)]
            for i in range(data.dof)
        ],
        "chi2": _float_to_rational_str(float(data.chi2)),
    }
    if data.moments is not None:
        if data.moments.rational_intervals is not None:
            out["moments"] = [[a, b] for a, b in data.moments.rational_intervals]
        else:
            out["moments"] = [
                [
                    _float_to_rational_str(float(data.moments.low[k])),
                    _float_to_rational_str(float(data.moments.high[k])),
                ]
                for k in range(len(data.moments.low))
            ]
    return out


def _unpack_projected_moments(
    m_proj: NDArray[np.float64] | None,
    dim: int,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]] | None:
    if m_proj is None:
        return None
    h = dim * dim
    return (
        unpack_hermitian(m_proj[:h], dim),
        unpack_hermitian(m_proj[h : 2 * h], dim),
        unpack_hermitian(m_proj[2 * h :], dim),
    )


@dataclass(frozen=True)
class RationalCertificate:
    """Immutable self-contained zero-float verifiable rational certificate."""

    _payload_json: str = field(repr=False)
    _verified_json: str = field(repr=False)

    def __init__(self, payload: dict[str, Any], verified: dict[str, Any]) -> None:
        object.__setattr__(self, "_payload_json", json.dumps(payload, separators=(",", ":")))
        object.__setattr__(self, "_verified_json", json.dumps(verified, separators=(",", ":")))

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self._payload_json)

    @property
    def verified(self) -> dict[str, Any]:
        return json.loads(self._verified_json)

    @property
    def status(self) -> AuditStatus:
        return self.verified["status"]

    @property
    def ticks(self) -> tuple[int, int]:
        t = self.verified["ticks"]
        return int(t[0]), int(t[1])

    @property
    def gamma_lower_exact(self) -> Fraction:
        return Fraction(self.ticks[0], GRID)

    @property
    def gamma_upper_exact(self) -> Fraction:
        return Fraction(self.ticks[1], GRID)

    @property
    def gamma_lower_str(self) -> str:
        return str(self.verified["gamma_lower"])

    @property
    def gamma_upper_str(self) -> str:
        return str(self.verified["gamma_upper"])

    @property
    def gamma_lower(self) -> float:
        """Outward-rounded (<= exact) float64 lower bound on gamma_min."""
        return _ticks_to_outward_floats(*self.ticks)[0]

    @property
    def gamma_upper(self) -> float:
        """Outward-rounded (>= exact) float64 upper bound on gamma_min."""
        return _ticks_to_outward_floats(*self.ticks)[1]

    def to_dict(self) -> dict[str, Any]:
        return self.payload

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(self._payload_json, encoding="utf-8")
        return p


def _certify_from_raw(
    data: MatsubaraData,
    raw: RawSDPSolution,
    instance_dict: dict[str, Any],
) -> tuple[RationalCertificate, DiscreteSpectrum, float, float]:
    spec, rat_atoms, t_mix, gamma_real = realize_strictly_feasible_spectrum(data, raw)
    payload: dict[str, Any] = {
        "schema": "greencert.v1",
        "instance": copy.deepcopy(instance_dict),
        "dual": raw.dual_cols,
        "atoms": rat_atoms,
    }
    ver_initial = verify_certificate_dict(payload)
    payload["ticks"] = ver_initial["ticks"]
    ver_final = verify_certificate_dict(payload)
    return RationalCertificate(payload=payload, verified=ver_final), spec, t_mix, gamma_real


def audit_causality(
    data: MatsubaraData,
    *,
    certify: bool = False,
    realize_spectrum: bool = True,
    whitening_scales: tuple[float, ...] = (1.0, 0.15, 0.03, 3.0),
    tol: float = 1e-10,
    max_iter: int = 250,
    decision_margin: float = 1e-4,
) -> CausalAuditResult:
    """Audit causality of correlated Matsubara Green's function data and compute causal projection.

    In numerical mode (``certify=False``), every decisive verdict is backed by both
    primal feasibility and an exact-arithmetic check of the solver's PSD dual witness
    whenever the dual bound is nontrivial or reversed; unresolved primal-dual gaps across
    ``1.0`` or values inside ``[1 - decision_margin, 1 + decision_margin]`` return
    ``'indeterminate'``.
    """
    if not (math.isfinite(decision_margin) and decision_margin >= 0.0):
        raise ContractError(
            f"decision_margin must be finite and nonnegative, got {decision_margin!r}"
        )
    if certify and data.moments is not None and not data.moments.has_strictly_positive_widths:
        raise ContractError(
            "Exact rational certification requires strictly positive moment half-widths so "
            "quantized rational atoms can satisfy every interval. Use a positive tolerance "
            "(e.g. half_width=1e-8) or call audit_causality(..., certify=False)."
        )

    obs_m = data.moments.center if data.moments is not None else None
    P_obs = build_pick_matrix(data.freqs, data.y, data.dim, obs_m)
    pick_obs_min = float(np.linalg.eigvalsh(P_obs)[0])

    if certify:
        inst_dict = _instance_to_rational_dict(data)
        best: tuple[int, RawSDPSolution, RationalCertificate, DiscreteSpectrum, float, float] | None = None
        last_err: Exception | None = None
        for scale in whitening_scales:
            try:
                raw = solve_pick_sdp(
                    data,
                    whitening_scale=scale,
                    tol=tol,
                    max_iter=max_iter,
                    allow_inaccurate=True,
                )
                cert, spec, t_mix, gamma_real = _certify_from_raw(data, raw, inst_dict)
            except Exception as exc:
                last_err = exc
                continue
            lo_t, hi_t = cert.ticks
            gap = hi_t - lo_t
            if best is None or gap < best[0]:
                best = (gap, raw, cert, spec, t_mix, gamma_real)
            if gap <= 50_000:
                break
        if best is None:
            raise SolverFailedError(f"Certification failed across all scales: {last_err}") from last_err

        _, raw_best, cert_best, _, t_mix_best, _ = best
        lo_f, hi_f = cert_best.gamma_lower, cert_best.gamma_upper
        # Reconstruct witness directly from the verified exact rational atoms in the certificate
        cert_payload = cert_best.payload
        verified_spec = _spectrum_from_rational_atoms(cert_payload["atoms"], data.dim)

        # Require STRICT interval containment (zero decision-crossing tolerance!)
        raw_consistent = raw_best.primal_feasible and (lo_f <= raw_best.gamma_num <= hi_f)
        diag: dict[str, Any] = {
            "raw_solver": dict(raw_best.diagnostics),
            "anchor_mix": t_mix_best,
            "certified_width": format_ticks(cert_best.ticks[1] - cert_best.ticks[0]),
            "whitening_scale": raw_best.diagnostics["whitening_scale"],
            "psd_dim": raw_best.diagnostics["psd_dim"],
            "n_vars": raw_best.diagnostics["n_vars"],
        }

        if raw_consistent:
            y_out = raw_best.y_proj
            m_out = raw_best.m_proj
            z_out = raw_best.z_opt
            gamma_out = raw_best.gamma_num
            pick_proj_min = float(raw_best.diagnostics["pick_min_eig_proj"])
            diag["projection_source"] = "sdp_primal"
        else:
            y_out = pack_H_series(verified_spec.evaluate_H(data.freqs))
            L_cov = cholesky(data.cov, lower=True, check_finite=False)
            z_out = np.linalg.solve(L_cov, y_out - data.y)
            gamma_witness = float(np.linalg.norm(z_out)) / data.chi
            # Clamp only tiny float64 ULP drift outside the exact rational verified sandwich
            gamma_out = min(hi_f, max(lo_f, gamma_witness))
            if data.moments is not None:
                sm0, sm1, sm2 = verified_spec.evaluate_moments()
                m_out = np.concatenate(
                    [pack_hermitian(sm0), pack_hermitian(sm1), pack_hermitian(sm2)]
                )
            else:
                m_out = None
            pick_proj_min = float(
                np.linalg.eigvalsh(build_pick_matrix(data.freqs, y_out, data.dim, m_out))[0]
            )
            diag["projection_source"] = "certified_witness"
            diag["gamma_witness_float"] = gamma_witness

        return CausalAuditResult(
            status=cert_best.status,
            gamma_min=gamma_out,
            gamma_lower=lo_f,
            gamma_upper=hi_f,
            projected_G=unpack_greens_series(y_out, data.n_freq, data.dim),
            projected_H=unpack_H_series(y_out, data.n_freq, data.dim),
            projected_moments=_unpack_projected_moments(m_out, data.dim),
            whitened_residual=z_out,
            per_frequency_shift=data.per_frequency_marginal_distance(y_out),
            pick_min_eigenvalue_observed=pick_obs_min,
            pick_min_eigenvalue_projected=pick_proj_min,
            witness_spectrum=verified_spec,
            solver_status=raw_best.solver_status,
            solve_sec=raw_best.solve_sec,
            diagnostics=diag,
            certificate=cert_payload,
            gamma_lower_str=cert_best.gamma_lower_str,
            gamma_upper_str=cert_best.gamma_upper_str,
        )

    # Fast numerical mode with exact-arithmetic dual verification against float64 cancellation
    best_num: tuple[tuple[int, int, int, float], RawSDPSolution, float, bool] | None = None
    last_num_err: Exception | None = None
    for scale in whitening_scales:
        try:
            cand = solve_pick_sdp(
                data,
                whitening_scale=scale,
                tol=tol,
                max_iter=max_iter,
                allow_inaccurate=False,
            )
        except Exception as exc:
            last_num_err = exc
            continue

        dual_lb = cand.gamma_dual_lb
        dual_exact_checked = False
        reversed_float = dual_lb > cand.gamma_num + 1e-4 * max(1.0, cand.gamma_num)
        # Recompute exact cancellation-free dual lower bound whenever dual is nontrivial or reversed
        if dual_lb > 0.5 or reversed_float or cand.gamma_num > 0.5:
            dual_lb = exact_dual_lower_bound(cand.dual_cols, data)
            dual_exact_checked = True

        signed_gap = cand.gamma_num - dual_lb
        is_reversed = signed_gap < -1e-3 * max(1.0, cand.gamma_num, dual_lb)
        abs_gap = abs(signed_gap)
        rel_gap = abs_gap / max(1.0, cand.gamma_num, dual_lb)
        key = (
            0 if cand.primal_witness_close else 1,
            0 if cand.primal_feasible else 1,
            0 if not is_reversed else 1,
            rel_gap,
        )
        if best_num is None or key < best_num[0]:
            best_num = (key, cand, dual_lb, dual_exact_checked)

        straddles_one = dual_lb <= 1.0 + decision_margin and cand.gamma_num >= 1.0 - decision_margin
        if (
            cand.primal_witness_close
            and cand.primal_feasible
            and not is_reversed
            and rel_gap <= 1e-4
            and (not straddles_one or abs_gap <= 1e-4)
        ):
            break

    if best_num is None:
        raise SolverFailedError(f"SDP solve failed across all scales: {last_num_err}") from last_num_err

    _, raw_num, dual_lb_eff, dual_exact_checked = best_num
    if not raw_num.primal_feasible:
        raise SolverFailedError(
            "Numerical SDP did not produce a primal-feasible Pick projection across all whitening "
            f"scales (best pick_min_eig={raw_num.diagnostics['pick_min_eig_proj']:.3e}). "
            "Try selecting fewer or log-spaced nodes via data.select_log_nodes(n_nodes)."
        )

    signed_gap_eff = raw_num.gamma_num - dual_lb_eff
    is_reversed_eff = signed_gap_eff < -1e-3 * max(1.0, raw_num.gamma_num, dual_lb_eff)

    spec_opt: DiscreteSpectrum | None = None
    diag_num = dict(raw_num.diagnostics)
    diag_num["gamma_dual_lb_used"] = dual_lb_eff
    diag_num["dual_exact_checked"] = dual_exact_checked
    diag_num["duality_gap_used"] = signed_gap_eff
    diag_num["projection_source"] = "sdp_primal"
    if realize_spectrum:
        try:
            max_extra = max(0.05, 0.05 * raw_num.gamma_num)
            spec_opt, _, t_mix, gamma_real = realize_strictly_feasible_spectrum(
                data,
                raw_num,
                require_cholesky=False,
                max_mix=0.25,
                baseline_gamma=raw_num.gamma_num,
                max_extra_gamma=max_extra,
            )
            diag_num["anchor_mix"] = t_mix
            diag_num["gamma_witness"] = gamma_real
        except SolverFailedError:
            spec_opt = None
            diag_num["anchor_mix"] = None

    # Decisive verdicts require constructive two-sided backing:
    # - 'falsified' requires exact-arithmetic dual lower bound > 1 + margin
    # - 'compatible' requires a Cholesky-verified strictly PD primal witness with gamma_w < 1 - margin,
    #   non-reversed bounds, AND both primal & dual < 1 - margin!
    primal_w = raw_num.gamma_primal_witness
    if dual_exact_checked and dual_lb_eff > 1.0 + decision_margin and raw_num.gamma_num > 1.0 + decision_margin:
        status: AuditStatus = "falsified"
    elif (
        not is_reversed_eff
        and raw_num.primal_witness_close
        and primal_w is not None
        and primal_w < 1.0 - decision_margin
        and raw_num.gamma_num < 1.0 - decision_margin
        and dual_lb_eff < 1.0 - decision_margin
    ):
        status = "compatible"
    else:
        status = "indeterminate"

    # Prefer returning the Higham-Cholesky-validated strictly PD witness (y_w, m_w) whenever it
    # is close to y_proj so projected_G is guaranteed strictly causal (not boundary-infeasible!)
    if raw_num.primal_witness_close and raw_num.y_primal_witness is not None:
        y_out_num = raw_num.y_primal_witness
        m_out_num = raw_num.m_primal_witness
        L_cov_num = cholesky(data.cov, lower=True, check_finite=False)
        z_out_num = np.linalg.solve(L_cov_num, y_out_num - data.y)
        pick_proj_min_num = float(
            np.linalg.eigvalsh(build_pick_matrix(data.freqs, y_out_num, data.dim, m_out_num))[0]
        )
        diag_num["projection_source"] = "validated_primal_witness"
    else:
        y_out_num = raw_num.y_proj
        m_out_num = raw_num.m_proj
        z_out_num = raw_num.z_opt
        pick_proj_min_num = float(raw_num.diagnostics["pick_min_eig_proj"])
        diag_num["projection_source"] = "sdp_primal"

    return CausalAuditResult(
        status=status,
        gamma_min=raw_num.gamma_num,
        gamma_lower=None,
        gamma_upper=None,
        projected_G=unpack_greens_series(y_out_num, data.n_freq, data.dim),
        projected_H=unpack_H_series(y_out_num, data.n_freq, data.dim),
        projected_moments=_unpack_projected_moments(m_out_num, data.dim),
        whitened_residual=z_out_num,
        per_frequency_shift=data.per_frequency_marginal_distance(y_out_num),
        pick_min_eigenvalue_observed=pick_obs_min,
        pick_min_eigenvalue_projected=pick_proj_min_num,
        witness_spectrum=spec_opt,
        solver_status=raw_num.solver_status,
        solve_sec=raw_num.solve_sec,
        diagnostics=diag_num,
        certificate=None,
    )


def project_causal(
    data: MatsubaraData,
    *,
    strict_interior: bool = False,
    max_extra_gamma: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 250,
) -> NDArray[np.complex128]:
    """Return the Mahalanobis-closest causal Matsubara Green's function G_proj(i*omega_n).

    When ``strict_interior=True``, first establishes the best validated SDP projection
    ``baseline_gamma`` across whitening scales, then requires a Cholesky-verified strictly
    positive-definite finite-atom realization whose extra displacement above ``baseline_gamma``
    does not exceed ``max_extra_gamma`` (default ``max(0.05, 0.05 * baseline_gamma)``).
    """
    base = audit_causality(data, certify=False, realize_spectrum=False, tol=tol, max_iter=max_iter)
    if not strict_interior:
        if not base.diagnostics.get("primal_witness_close", False):
            raise SolverFailedError(
                "Could not verify a strictly causal primal witness close to the SDP projection "
                f"(gamma_min={base.gamma_min:.6f}, gamma_primal_witness={base.diagnostics.get('gamma_primal_witness')}). "
                "Try selecting fewer or log-spaced nodes via select_log_nodes()."
            )
        G_out = base.projected_G
        return G_out[:, 0, 0] if data.dim == 1 else G_out

    baseline_gamma = base.gamma_min
    budget = max_extra_gamma if max_extra_gamma is not None else max(0.05, 0.05 * baseline_gamma)
    best_scale = float(base.diagnostics["whitening_scale"])
    scales = (best_scale,) + tuple(s for s in (1.0, 0.15, 0.03, 3.0) if s != best_scale)

    last_err: Exception | None = None
    for scale in scales:
        try:
            raw = solve_pick_sdp(
                data,
                whitening_scale=scale,
                tol=tol,
                max_iter=max_iter,
                allow_inaccurate=False,
            )
            if not raw.primal_feasible:
                continue
            spec, _, _, _ = realize_strictly_feasible_spectrum(
                data,
                raw,
                require_cholesky=True,
                max_mix=0.25,
                baseline_gamma=baseline_gamma,
                max_extra_gamma=budget,
            )
            G_out = spec.evaluate_greens(data.freqs)
            return G_out[:, 0, 0] if data.dim == 1 else G_out
        except Exception as exc:
            last_err = exc
            continue
    raise SolverFailedError(
        f"Could not produce a Cholesky-verified strict-interior causal projection within "
        f"displacement budget {budget:.3e} above baseline gamma {baseline_gamma:.6f}: {last_err}. "
        "Try selecting fewer or log-spaced nodes via select_log_nodes()."
    ) from last_err


def certify_causality(
    data: MatsubaraData,
    *,
    whitening_scales: tuple[float, ...] = (1.0, 0.15, 0.03, 3.0),
    tol: float = 1e-10,
    max_iter: int = 250,
) -> RationalCertificate:
    """Compute and independently verify a self-contained zero-float rational certificate."""
    res = audit_causality(
        data,
        certify=True,
        realize_spectrum=True,
        whitening_scales=whitening_scales,
        tol=tol,
        max_iter=max_iter,
    )
    assert res.certificate is not None
    ver = verify_certificate_dict(res.certificate)
    return RationalCertificate(payload=res.certificate, verified=ver)


def verify_certificate(
    certificate: dict[str, Any],
    instance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independently verify a rational certificate dict using pure-stdlib exact arithmetic."""
    return verify_certificate_dict(certificate, instance)


__all__ = [
    "RationalCertificate",
    "audit_causality",
    "project_causal",
    "certify_causality",
    "verify_certificate",
    "verify_certificate_file",
]
