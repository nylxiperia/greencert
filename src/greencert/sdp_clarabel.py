"""Native Clarabel SOC + PSD conic solver for Matsubara causality auditing & projection.

Zero CVXPY dependency. Solves the exact Mahalanobis distance to the Pick (or Pick + M0, M1, M2)
Hermitian PSD cone using Pick-level scale normalization, full-box Hankel anchor search,
scale-adaptive atom quantization, and exact-arithmetic dual verification for decisive bounds.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import clarabel as _clarabel_mod
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cholesky, eigh

from .coords import (
    build_pick_matrix,
    pack_H_series,
    pack_hermitian,
    unpack_H_series,
    unpack_hermitian,
    upper_pairs,
)
from .domain import DiscreteSpectrum, MatsubaraData
from .exceptions import ContractError, SolverFailedError
from .verify_cert import _dot as _exact_dot
from .verify_cert import _dual_coefficients as _exact_dual_coefficients

clarabel: Any = _clarabel_mod

SQRT2 = math.sqrt(2.0)


def _realify(A: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Lossless real symmetric representation [[Re A, -Im A], [Im A, Re A]] of Hermitian A."""
    re = np.real(A)
    im = np.imag(A)
    return np.block([[re, -im], [im, re]])


def _sym(A: NDArray[np.complex128]) -> NDArray[np.complex128]:
    return 0.5 * (A + A.conj().T)


def _hermitian_basis(dim: int) -> list[NDArray[np.complex128]]:
    """Canonical basis of d x d Hermitian matrices matching pack_hermitian order."""
    basis: list[NDArray[np.complex128]] = []
    for k in range(dim):
        e = np.zeros((dim, dim), dtype=np.complex128)
        e[k, k] = 1.0
        basis.append(e)
    for i, j in upper_pairs(dim):
        e_re = np.zeros((dim, dim), dtype=np.complex128)
        e_re[i, j] = 1.0
        e_re[j, i] = 1.0
        basis.append(e_re)
        e_im = np.zeros((dim, dim), dtype=np.complex128)
        e_im[i, j] = 1.0j
        e_im[j, i] = -1.0j
        basis.append(e_im)
    return basis


def _svec_indices(n_psd: int) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Precompute upper-triangular column-major (rows, cols, scale) for Clarabel PSDTriangleConeT."""
    cols = np.concatenate([np.full(c + 1, c, dtype=np.intp) for c in range(n_psd)])
    rows = np.concatenate([np.arange(c + 1, dtype=np.intp) for c in range(n_psd)])
    scale = np.where(rows == cols, 1.0, SQRT2)
    return rows, cols, scale


def _unpack_svec(vec: NDArray[np.float64], n_psd: int) -> NDArray[np.float64]:
    """Unpack a Clarabel PSDTriangleConeT vector into a symmetric (n_psd, n_psd) matrix."""
    rows, cols, scale = _svec_indices(n_psd)
    mat = np.zeros((n_psd, n_psd), dtype=np.float64)
    vals = vec / scale
    mat[rows, cols] = vals
    mat[cols, rows] = vals
    return mat


def _find_strictly_pd_moment_point(data: MatsubaraData) -> NDArray[np.float64]:
    """Find a moment vector inside data.moments whose 2d x 2d Hankel block [[M0, M1], [M1, M2]] > 0.

    Tries the center first; if not strictly PD, solves a tiny 4d x 4d Clarabel SDP maximizing
    the minimum eigenvalue of the Hankel block over ALL free moment coordinates in the box.
    """
    assert data.moments is not None
    d = data.dim
    h = d * d

    def _hankel(mv: NDArray[np.float64]) -> NDArray[np.complex128]:
        m0 = unpack_hermitian(mv[:h], d)
        m1 = unpack_hermitian(mv[h : 2 * h], d)
        m2 = unpack_hermitian(mv[2 * h :], d)
        return _sym(np.block([[m0, m1], [m1, m2]]))

    c = data.moments.center.copy()
    if float(np.linalg.eigvalsh(_hankel(c))[0]) > 0.0:
        return c

    hw = data.moments.half_width
    free_idx = np.where(hw > 0.0)[0]
    if len(free_idx) > 0:
        # Tiny feasibility SDP: max t s.t. -1 <= u <= 1, R(H(c + w*u)) - t I >= 0
        k_free = len(free_idx)
        n_psd = 4 * d
        rows_tri, cols_tri, scale_tri = _svec_indices(n_psd)
        n_tri = len(rows_tri)
        H0 = _realify(_hankel(c))
        h_scale = max(float(np.max(np.abs(H0))), float(np.max(hw)), 1e-300)
        b_psd = (H0 / h_scale)[rows_tri, cols_tri] * scale_tri

        A_psd_cols = np.zeros((n_tri, 1 + k_free), dtype=np.float64)
        eye_r = np.eye(n_psd, dtype=np.float64)
        A_psd_cols[:, 0] = eye_r[rows_tri, cols_tri] * scale_tri  # -t I -> A_t = +I
        for j, idx_m in enumerate(free_idx):
            e_m = np.zeros(3 * h, dtype=np.float64)
            e_m[idx_m] = hw[idx_m] / h_scale
            Rm = _realify(_hankel(e_m))
            A_psd_cols[:, 1 + j] = -(Rm[rows_tri, cols_tri] * scale_tri)

        n_var = 1 + k_free
        q_obj = np.zeros(n_var, dtype=np.float64)
        q_obj[0] = -1.0  # maximize t
        P_obj = sp.csc_matrix((n_var, n_var), dtype=np.float64)

        eye_k = sp.eye(k_free, format="csc", dtype=np.float64)
        z_col = sp.csc_matrix((2 * k_free, 1), dtype=np.float64)
        A_box = sp.hstack([z_col, sp.vstack([eye_k, -eye_k], format="csc")], format="csc")
        b_box = np.ones(2 * k_free, dtype=np.float64)
        # Keep t bounded so problem is never unbounded
        A_t = sp.csc_matrix(([1.0], ([0], [0])), shape=(1, n_var), dtype=np.float64)
        b_t = np.array([10.0], dtype=np.float64)

        A_full = sp.vstack([A_t, A_box, sp.csc_matrix(A_psd_cols)], format="csc")
        b_full = np.concatenate([b_t, b_box, b_psd])
        cones = [
            clarabel.NonnegativeConeT(1 + 2 * k_free),
            clarabel.PSDTriangleConeT(n_psd),
        ]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        sol = clarabel.DefaultSolver(P_obj, q_obj, A_full, b_full, cones, settings).solve()
        if str(sol.status) in {"Solved", "AlmostSolved"} and np.all(np.isfinite(sol.x)):
            u_opt = np.clip(np.asarray(sol.x[1:], dtype=np.float64), -1.0, 1.0)
            # Pull slightly toward interior of box if strictly positive widths exist
            for shrink in (0.95, 1.0):
                cand = c.copy()
                cand[free_idx] = c[free_idx] + shrink * hw[free_idx] * u_opt
                if float(np.linalg.eigvalsh(_hankel(cand))[0]) > 0.0:
                    return cand

    min_ev = float(np.linalg.eigvalsh(_hankel(c))[0])
    raise ContractError(
        "No strictly positive-definite Hankel point [[M0, M1], [M1, M2]] > 0 exists inside the "
        f"moment box (center min eigenvalue = {min_ev:.3e}). Singular moment faces are not "
        "supported by interior-point anchor search; widen the moment intervals slightly or "
        "verify singular witnesses directly via verify_certificate()."
    )


def _build_interior_anchor(
    freqs: NDArray[np.float64],
    dim: int,
    m_anchor: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Construct a strictly PD reference point (y_ref, m_ref) matching m_anchor (if provided)."""
    s = freqs
    d = dim
    n_freq = len(s)

    if m_anchor is None:
        x = np.unique(np.concatenate([[0.0], s, -s, 0.5 * s, -0.5 * s, 2.0 * s, -2.0 * s]))
        s_med = float(np.median(s))
        w = 1.0 / (1.0 + (x / s_med) ** 2)
        w = w / np.sum(w)
        eye_d = np.eye(d, dtype=np.complex128)
        H_ref = np.array([np.sum(w / (float(t) + 1j * x)) * eye_d for t in s])
        return pack_H_series(H_ref), None

    h = d * d
    m0 = unpack_hermitian(m_anchor[:h], d)
    m1 = unpack_hermitian(m_anchor[h : 2 * h], d)
    m2 = unpack_hermitian(m_anchor[2 * h :], d)
    hankel = _sym(np.block([[m0, m1], [m1, m2]]))
    min_ev = float(np.linalg.eigvalsh(hankel)[0])
    if min_ev <= 0.0:
        raise ContractError(
            f"Moment anchor Hankel matrix is not strictly positive definite (min eig = {min_ev:.3e})"
        )

    tr_m0 = max(1e-12, float(np.real(np.trace(m0))))
    tr_m2 = max(1e-12, float(np.real(np.trace(m2))))
    x_rms = math.sqrt(tr_m2 / tr_m0)
    n_bg = max(100, 4 * n_freq + 20)
    theta = np.pi * (np.arange(n_bg) + 0.5) / n_bg - 0.5 * np.pi
    x = np.tan(theta)
    w_bg = (1.0 + x * x) ** -1.5
    w_bg /= np.sum(w_bg)
    x = x * (x_rms / math.sqrt(float(w_bg @ (x * x))))
    mean_x2 = float(w_bg @ (x * x))
    delta = min_ev / (2.0 * max(1.0, mean_x2))

    rem = _sym(hankel - delta * np.kron(np.diag([1.0, mean_x2]), np.eye(d)))
    R = cholesky(rem, lower=True, check_finite=False)
    U = R[:d, :]
    T_jac = np.linalg.solve(U[:, :d], R[d:, :])
    X_jac = _sym(
        np.vstack([T_jac, np.hstack([T_jac[:, d:].conj().T, np.zeros((d, d), dtype=np.complex128)])])
    )

    eye_2d = np.eye(2 * d, dtype=np.complex128)
    eye_d = np.eye(d, dtype=np.complex128)
    H_ref = np.empty((n_freq, d, d), dtype=np.complex128)
    for k, t in enumerate(s):
        g_bg = np.sum(w_bg / (float(t) + 1j * x)) * eye_d
        g_jac = U @ np.linalg.solve(float(t) * eye_2d + 1j * X_jac, U.conj().T)
        H_ref[k] = delta * g_bg + g_jac
    return pack_H_series(H_ref), m_anchor.copy()


def _build_whitened_basis_svec(
    freqs: NDArray[np.float64],
    dim: int,
    T: NDArray[np.complex128],
    has_mom: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Compute svec(R(T P(e_r) T^H)) for all canonical data and moment basis directions."""
    n_freq = len(freqs)
    h_sz = dim * dim
    dof = 2 * n_freq * h_sz
    sz = T.shape[0]
    n_psd = 2 * sz
    rows, cols, scale = _svec_indices(n_psd)
    n_tri = len(rows)

    basis_h = _hermitian_basis(dim)
    T_blocks = [T[:, dim * j : dim * (j + 1)] for j in range(n_freq + (2 if has_mom else 0))]

    B_data = np.empty((n_tri, dof), dtype=np.float64)
    for i in range(n_freq):
        si = float(freqs[i])
        Ti = T_blocks[i]
        Wi = np.zeros_like(Ti)
        for j in range(n_freq):
            sj = float(freqs[j])
            coeff = 0.5 / si if j == i else 1.0 / (si + sj)
            Wi += coeff * T_blocks[j]
        if has_mom:
            Wi += T_blocks[n_freq] - (1j * si) * T_blocks[n_freq + 1]

        base = 2 * i * h_sz
        for a, Ea in enumerate(basis_h):
            TiE = Ti @ Ea
            prod = TiE @ Wi.conj().T
            M_u = prod + prod.conj().T
            B_data[:, base + a] = _realify(M_u)[rows, cols] * scale
            M_v = 1j * prod - 1j * prod.conj().T
            B_data[:, base + h_sz + a] = _realify(M_v)[rows, cols] * scale

    if not has_mom:
        return B_data, None

    TN = T_blocks[n_freq]
    TN1 = T_blocks[n_freq + 1]
    sum_T = sum(T_blocks[:n_freq], np.zeros_like(TN))
    B_mom = np.empty((n_tri, 3 * h_sz), dtype=np.float64)
    for a, Ea in enumerate(basis_h):
        term = (-1j * (sum_T @ Ea)) @ TN1.conj().T
        M_0 = (TN @ Ea) @ TN.conj().T + term + term.conj().T
        B_mom[:, a] = _realify(M_0)[rows, cols] * scale
        t1 = (TN @ Ea) @ TN1.conj().T
        M_1 = t1 + t1.conj().T
        B_mom[:, h_sz + a] = _realify(M_1)[rows, cols] * scale
        M_2 = (TN1 @ Ea) @ TN1.conj().T
        B_mom[:, 2 * h_sz + a] = _realify(M_2)[rows, cols] * scale

    return B_data, B_mom


def _independent_dual_lower_bound(
    U_dual: NDArray[np.complex128],
    data: MatsubaraData,
    L: NDArray[np.float64],
    *,
    y_eval: NDArray[np.float64] | None = None,
    m_eval: NDArray[np.float64] | None = None,
) -> float:
    """Independently compute the float64 dual lower bound from PSD W = U_dual @ U_dual^H.

    When ``y_eval`` is provided, evaluates the required Mahalanobis correction starting from
    ``(y_eval, m_eval)`` (giving the exact direction-sensitive infeasibility of a projection!).
    """
    W = _sym(U_dual @ U_dual.conj().T)
    d = data.dim
    h = d * d
    n = data.n_freq
    has_mom = data.moments is not None
    freqs = data.freqs
    pairs = upper_pairs(d)

    c_vec = np.zeros(data.dof, dtype=np.float64)
    d_vec = np.zeros(3 * h, dtype=np.float64) if has_mom else None

    def _pair_block(bi: int, bj: int, real_c: float, imag_c: float = 0.0) -> NDArray[np.float64]:
        blk = W[d * bi : d * (bi + 1), d * bj : d * (bj + 1)]
        out = np.empty(h, dtype=np.float64)
        diag_re = np.real(np.diag(blk))
        diag_im = np.imag(np.diag(blk))
        out[:d] = diag_re * real_c + diag_im * imag_c
        idx = d
        for k, m in pairs:
            u = blk[k, m]
            w = blk[m, k]
            re_a = float(u.real + w.real)
            im_a = float(u.imag + w.imag)
            re_b = float(u.imag - w.imag)
            im_b = float(w.real - u.real)
            out[idx] = re_a * real_c + im_a * imag_c
            out[idx + 1] = re_b * real_c + im_b * imag_c
            idx += 2
        return out

    for i in range(n):
        si = float(freqs[i])
        base = 2 * h * i
        for j in range(n):
            w_st = 2.0 / (si + float(freqs[j]))
            c_vec[base : base + h] += _pair_block(i, j, w_st, 0.0)
            c_vec[base + h : base + 2 * h] += _pair_block(i, j, 0.0, w_st)
        if has_mom:
            assert d_vec is not None
            c_vec[base : base + h] += _pair_block(i, n, 2.0, 0.0)
            c_vec[base + h : base + 2 * h] += _pair_block(i, n, 0.0, 2.0)
            c_vec[base : base + h] += _pair_block(i, n + 1, 0.0, 2.0 * si)
            c_vec[base + h : base + 2 * h] += _pair_block(i, n + 1, -2.0 * si, 0.0)
            d_vec[:h] += _pair_block(i, n + 1, 0.0, -2.0)

    if has_mom:
        assert d_vec is not None
        d_vec[:h] += _pair_block(n, n, 1.0, 0.0)
        d_vec[h : 2 * h] += _pair_block(n, n + 1, 2.0, 0.0)
        d_vec[2 * h :] += _pair_block(n + 1, n + 1, 1.0, 0.0)

    y_use = data.y if y_eval is None else y_eval
    b_val = float(c_vec @ y_use)
    if has_mom:
        assert data.moments is not None and d_vec is not None
        if m_eval is not None:
            b_val += float(d_vec @ m_eval)
        else:
            b_val += float(d_vec @ data.moments.center + np.abs(d_vec) @ data.moments.half_width)

    lt_c = L.T @ c_vec
    denom_sqrt = data.chi * float(np.linalg.norm(lt_c))
    if b_val >= 0.0:
        return 0.0
    if denom_sqrt <= 0.0 or not math.isfinite(denom_sqrt):
        return math.inf
    return float(-b_val / denom_sqrt)


def exact_dual_lower_bound(
    dual_cols: list[list[int]],
    data: MatsubaraData,
) -> float:
    """Compute a cancellation-free exact rational lower bound from integer dual columns.

    Uses exact rational ``b = c^T y + d^T m_center + |d|^T m_hw`` and exact ``D_c = chi^2 * c^T cov c``
    (zero float cancellation — guaranteed <= true gamma_min for the represented data).
    """
    has_mom = data.moments is not None
    rs = data.rational_source
    if rs is not None:
        freq_q = [Fraction(v) for v in rs["freq"]]
        y_q = [Fraction(v) for v in rs["y"]]
        cov_q = [[Fraction(v) for v in row] for row in rs["cov"]]
        chi2_q = Fraction(rs["chi2"])
        if has_mom:
            m_lo = [Fraction(p[0]) for p in rs["moments"]]
            m_hi = [Fraction(p[1]) for p in rs["moments"]]
            c_m = [(a + b) / 2 for a, b in zip(m_lo, m_hi, strict=True)]
            w_m = [(b - a) / 2 for a, b in zip(m_lo, m_hi, strict=True)]
        else:
            c_m, w_m = [], []
    else:
        freq_q = [Fraction(repr(float(v))) for v in data.freqs]
        y_q = [Fraction(repr(float(v))) for v in data.y]
        cov_arr = data.cov
        cov_q = [[Fraction(repr(float(cov_arr[i, j]))) for j in range(data.dof)] for i in range(data.dof)]
        chi2_q = Fraction(repr(float(data.chi2)))
        if has_mom:
            assert data.moments is not None
            m_lo = [Fraction(repr(float(v))) for v in data.moments.low]
            m_hi = [Fraction(repr(float(v))) for v in data.moments.high]
            c_m = [(a + b) / 2 for a, b in zip(m_lo, m_hi, strict=True)]
            w_m = [(b - a) / 2 for a, b in zip(m_lo, m_hi, strict=True)]
        else:
            c_m, w_m = [], []

    c_q, d_q = _exact_dual_coefficients(dual_cols, has_mom, freq_q, data.dim)
    b_q = _exact_dot(c_q, y_q)
    if has_mom:
        b_q += _exact_dot(d_q, c_m) + _exact_dot([abs(v) for v in d_q], w_m)
    if b_q >= 0:
        return 0.0
    # Exact quadratic form c^T cov c (no LDL needed — O(D^2) exact multiply!)
    cov_c = [_exact_dot(row, c_q) for row in cov_q]
    denom_q = chi2_q * _exact_dot(c_q, cov_c)
    if denom_q <= 0:
        return 0.0
    lb_sq = (b_q * b_q) / denom_q
    val = math.sqrt(float(lb_sq))
    # Guarantee outward (downward) float bound
    if Fraction(val) * Fraction(val) > lb_sq:
        val = math.nextafter(val, -math.inf)
    return max(0.0, val)


def extract_discrete_spectrum(
    freqs: NDArray[np.float64],
    y: NDArray[np.float64],
    dim: int,
    moments_vec: NDArray[np.float64] | None = None,
) -> tuple[DiscreteSpectrum, list[list[str]]]:
    """Realize a strictly positive-definite Pick (or Pick+moments) point by <= d*(N+2) rank-1 atoms.

    Uses scale-adaptive integer quantization so tiny scales (e.g. 1e-42) never underflow to zero.
    """
    n_freq = len(freqs)
    has_mom = moments_vec is not None
    P = build_pick_matrix(freqs, y, dim, moments_vec)
    H = unpack_H_series(y, n_freq, dim)
    B = np.zeros_like(P)

    if has_mom:
        C = P[-2 * dim : -dim, :]
        B[-2 * dim : -dim, :] = P[-dim:, :]
    else:
        H_stack = np.vstack([H[k] for k in range(n_freq)])
        C = H_stack.conj().T

    for i in range(n_freq):
        si = float(freqs[i])
        ri = slice(dim * i, dim * (i + 1))
        B[ri, :] = 1j * (si * P[ri, :] - C)
    if has_mom:
        B[-dim:, :] = B[:, -dim:].conj().T

    x_eig, V = eigh(_sym(B), _sym(P), driver="gvd")
    U = C @ V
    if has_mom:
        mask = np.abs(x_eig) > 2.0
        if np.any(mask):
            U[:, mask] = (P[-dim:, :] @ V[:, mask]) / x_eig[mask]

    weights = np.empty((len(x_eig), dim, dim), dtype=np.complex128)
    rat_atoms: list[list[str]] = []
    max_u = float(np.max(np.abs(U))) if U.size > 0 else 0.0
    if max_u > 0.0 and math.isfinite(max_u):
        # Scale-adaptive decimal exponent: guarantee >= 20 significant digits even at 1e-42
        exp = max(20, 20 - int(math.floor(math.log10(max_u))))
    else:
        exp = 20
    scale_int = 10**exp
    scale2 = scale_int * scale_int
    pairs = upper_pairs(dim)

    for k_idx, (t_val, col) in enumerate(zip(x_eig, U.T, strict=True)):
        w_mat = np.outer(col, col.conj())
        weights[k_idx] = _sym(w_mat)

        # Quantize via Fraction(repr(float)) * scale_int to avoid float overflow for extreme exp
        a = [round(Fraction(repr(float(z.real))) * scale_int) for z in col]
        b = [round(Fraction(repr(float(z.imag))) * scale_int) for z in col]
        rat_w: list[int] = [r * r + im * im for r, im in zip(a, b, strict=True)]
        for i, j in pairs:
            rat_w.append(a[i] * a[j] + b[i] * b[j])
            rat_w.append(b[i] * a[j] - a[i] * b[j])
        rat_atoms.append(
            [str(Fraction(repr(float(t_val))))] + [str(Fraction(v, scale2)) for v in rat_w]
        )

    return DiscreteSpectrum(positions=x_eig, weights=weights), rat_atoms


@dataclass(frozen=True)
class RawSDPSolution:
    """Low-level output of the native Clarabel SOC + PSD solve with independent checks."""

    gamma_num: float
    gamma_dual_lb: float
    gamma_primal_witness: float | None
    y_primal_witness: NDArray[np.float64] | None
    m_primal_witness: NDArray[np.float64] | None
    primal_witness_close: bool
    primal_feasible: bool
    z_opt: NDArray[np.float64]
    y_proj: NDArray[np.float64]
    m_proj: NDArray[np.float64] | None
    dual_cols: list[list[int]]
    whitening_T: NDArray[np.complex128]
    y_ref: NDArray[np.float64]
    m_ref: NDArray[np.float64] | None
    solver_status: str
    solve_sec: float
    diagnostics: dict[str, Any]


def solve_pick_sdp(
    data: MatsubaraData,
    *,
    whitening_scale: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 250,
    allow_inaccurate: bool = False,
) -> RawSDPSolution:
    """Solve the correlated Matsubara Pick (or Pick+moments) SDP via native Clarabel."""
    t0 = time.perf_counter()
    has_mom = data.moments is not None
    L = cholesky(data.cov, lower=True, check_finite=False)
    dof = data.dof

    # Compute Pick-level scale (immune to huge real shifts V_s that cancel in P(y)!)
    obs_m = data.moments.center if has_mom and data.moments is not None else None
    P_obs = build_pick_matrix(data.freqs, data.y, data.dim, obs_m)
    p_obs_scale = float(np.max(np.abs(P_obs)))

    # Compute Pick-matrix uncertainty scale induced by L (for relative feasibility & scaling)
    s_min = float(np.min(data.freqs))
    l_diag_std = np.sqrt(np.diag(data.cov))
    l_pick_scale = float(np.max(l_diag_std)) / s_min
    mag_candidates = [p_obs_scale, l_pick_scale]
    if has_mom:
        assert data.moments is not None
        mag_candidates.append(float(np.max(np.abs(data.moments.high - data.moments.low))))
    alpha = max(mag_candidates)
    if alpha <= 0.0 or not math.isfinite(alpha):
        alpha = 1.0

    y_sc = data.y / alpha
    L_sc = L / alpha
    if has_mom:
        assert data.moments is not None
        m_anchor_orig = _find_strictly_pd_moment_point(data)
        m_anchor_sc = m_anchor_orig / alpha
        m_center_sc = data.moments.center / alpha
        m_hw_sc = data.moments.half_width / alpha
    else:
        m_anchor_orig = None
        m_anchor_sc = None
        m_center_sc = None
        m_hw_sc = None

    y_ref_sc, m_ref_sc = _build_interior_anchor(data.freqs, data.dim, m_anchor_sc)
    y_ref = y_ref_sc * alpha
    m_ref = m_ref_sc * alpha if m_ref_sc is not None else None

    P_ref = build_pick_matrix(data.freqs, y_ref_sc, data.dim, m_ref_sc)
    lam, V_ref = eigh(P_ref)
    lam_max = float(lam[-1])
    if lam_max <= 0.0:
        raise SolverFailedError(
            f"Reference Pick anchor has non-positive max eigenvalue ({lam_max:.3e})"
        )
    lam_eff = np.maximum(lam, 1e-10 * lam_max)
    T = whitening_scale * (V_ref.conj().T / np.sqrt(lam_eff[:, None]))
    sz = len(lam)
    n_psd = 2 * sz
    rows_tri, cols_tri, scale_tri = _svec_indices(n_psd)
    n_tri = len(rows_tri)

    B_data, B_mom = _build_whitened_basis_svec(data.freqs, data.dim, T, has_mom)
    A_psd_z = -(B_data @ L_sc)

    if has_mom:
        assert m_center_sc is not None and m_hw_sc is not None and B_mom is not None
        free_idx = np.where(m_hw_sc > 0.0)[0]
        k_free = len(free_idx)
        A_psd_u = -(B_mom[:, free_idx] * m_hw_sc[None, free_idx]) if k_free > 0 else np.zeros((n_tri, 0))
    else:
        free_idx = np.array([], dtype=np.intp)
        k_free = 0
        A_psd_u = np.zeros((n_tri, 0), dtype=np.float64)

    P0 = _sym(T @ build_pick_matrix(data.freqs, y_sc, data.dim, m_center_sc) @ T.conj().T)
    b_psd = _realify(P0)[rows_tri, cols_tri] * scale_tri

    n_var = 1 + dof + k_free
    q_obj = np.zeros(n_var, dtype=np.float64)
    q_obj[0] = 1.0
    P_obj = sp.csc_matrix((n_var, n_var), dtype=np.float64)

    A_soc = sp.hstack(
        [
            -sp.eye(1 + dof, format="csc", dtype=np.float64),
            sp.csc_matrix((1 + dof, k_free), dtype=np.float64),
        ],
        format="csc",
    )
    b_soc = np.zeros(1 + dof, dtype=np.float64)
    cones: list[Any] = [clarabel.SecondOrderConeT(1 + dof)]
    A_blocks: list[sp.csc_matrix] = [A_soc]
    b_blocks: list[NDArray[np.float64]] = [b_soc]

    if k_free > 0:
        eye_k = sp.eye(k_free, format="csc", dtype=np.float64)
        zeros_left = sp.csc_matrix((2 * k_free, 1 + dof), dtype=np.float64)
        A_box = sp.hstack([zeros_left, sp.vstack([eye_k, -eye_k], format="csc")], format="csc")
        b_box = np.ones(2 * k_free, dtype=np.float64)
        cones.append(clarabel.NonnegativeConeT(2 * k_free))
        A_blocks.append(A_box)
        b_blocks.append(b_box)

    A_psd_dense = np.hstack([np.zeros((n_tri, 1), dtype=np.float64), A_psd_z, A_psd_u])
    A_psd = sp.csc_matrix(A_psd_dense)
    cones.append(clarabel.PSDTriangleConeT(n_psd))
    A_blocks.append(A_psd)
    b_blocks.append(b_psd)

    A_full = sp.vstack(A_blocks, format="csc")
    b_full = np.concatenate(b_blocks)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(max_iter)
    settings.tol_gap_abs = float(tol)
    settings.tol_gap_rel = float(tol)
    settings.tol_feas = float(tol)
    settings.max_threads = 1

    solver = clarabel.DefaultSolver(P_obj, q_obj, A_full, b_full, cones, settings)
    sol = solver.solve()
    solve_sec = time.perf_counter() - t0

    status_str = str(sol.status)
    accepted_statuses = (
        {"Solved", "AlmostSolved", "InsufficientProgress", "MaxIterations"}
        if allow_inaccurate
        else {"Solved", "AlmostSolved"}
    )
    if status_str not in accepted_statuses:
        raise SolverFailedError(
            f"Clarabel did not converge cleanly (status={status_str}). "
            "For large linearly spaced Matsubara grids, Pick matrices become exponentially "
            "ill-conditioned in float64; try selecting fewer or log-spaced nodes via "
            "data.select_log_nodes(n_nodes)."
        )
    x_sol = np.asarray(sol.x, dtype=np.float64)
    z_dual_full = np.asarray(sol.z, dtype=np.float64)
    if x_sol.shape != (n_var,) or not np.all(np.isfinite(x_sol)):
        raise SolverFailedError(f"Clarabel returned non-finite solution (status={status_str})")

    z_opt = x_sol[1 : 1 + dof]
    y_proj = data.y + L @ z_opt
    if has_mom:
        assert data.moments is not None
        m_proj = data.moments.center.copy()
        if k_free > 0:
            u_opt = x_sol[1 + dof :]
            m_proj[free_idx] = data.moments.center[free_idx] + data.moments.half_width[free_idx] * u_opt
            max_m_viol = float(np.max(np.abs(u_opt)) - 1.0)
        else:
            max_m_viol = 0.0
    else:
        m_proj = None
        max_m_viol = 0.0

    psd_offset = (1 + dof) + (2 * k_free)
    z_psd_vec = z_dual_full[psd_offset : psd_offset + n_tri]
    Z_mat = _unpack_svec(z_psd_vec, n_psd)
    Z_mat = 0.5 * (Z_mat + Z_mat.T)

    W = _sym(Z_mat[:sz, :sz] + Z_mat[sz:, sz:] + 1j * (Z_mat[sz:, :sz] - Z_mat[:sz, sz:]))
    e_w, V_w = eigh(W)
    U_dual = T.conj().T @ (V_w * np.sqrt(np.maximum(e_w, 0.0)))
    max_u = float(np.max(np.abs(U_dual)))
    U_norm = U_dual / max_u if max_u > 0.0 else U_dual
    dual_scale = 1e14
    stacked_u = np.vstack([U_norm.real, U_norm.imag]).T
    dual_cols: list[list[int]] = [
        [int(round(float(val) * dual_scale)) for val in row] for row in stacked_u
    ]
    dual_cols = [col for col in dual_cols if any(col)]
    if not dual_cols:
        dual_cols = [[1] + [0] * (2 * sz - 1)]

    # Independent direction-sensitive primal feasibility check!
    # Every negative eigenvector v of P_proj defines a rank-1 PSD witness W = v v^H;
    # its Mahalanobis infeasibility delta_gamma_v measures how many sigma are still needed
    # along direction v to restore PSD (immune to heterogeneous std masking!).
    P_proj = build_pick_matrix(data.freqs, y_proj, data.dim, m_proj)
    P_proj_sc = P_proj / alpha
    P_scaled = _sym(T @ P_proj_sc @ T.conj().T)
    p_eigs, p_vecs = eigh(P_proj)
    p_min = float(p_eigs[0])
    scaled_min = float(np.linalg.eigvalsh(P_scaled)[0])
    z_min = float(np.linalg.eigvalsh(Z_mat)[0])
    w_min = float(e_w[0])
    comp = float(abs(np.vdot(_realify(P_scaled), Z_mat)))
    gamma_num = float(np.linalg.norm(z_opt)) / data.chi
    gamma_dual_lb = _independent_dual_lower_bound(U_norm, data, L)

    max_dir_infeas = 0.0
    for ev, vec in zip(p_eigs, p_vecs.T, strict=True):
        if float(ev) < 0.0:
            dir_infeas = _independent_dual_lower_bound(vec[:, None], data, L, y_eval=y_proj, m_eval=m_proj)
            if dir_infeas > max_dir_infeas:
                max_dir_infeas = dir_infeas

    # Also check uncertainty-balanced congruence D_het @ P_proj @ D_het so large std at one
    # frequency cannot mask a decisive negative direction at a tightly-constrained frequency.
    block_dof = 2 * data.dim * data.dim
    freq_scales = np.array(
        [
            max(float(np.max(l_diag_std[k * block_dof : (k + 1) * block_dof])) / float(data.freqs[k]), 1e-300)
            for k in range(data.n_freq)
        ],
        dtype=np.float64,
    )
    d_list = [np.repeat(1.0 / np.sqrt(freq_scales), data.dim)]
    if has_mom:
        assert data.moments is not None
        h_sz = data.dim * data.dim
        m0_sc = max(float(np.max(data.moments.half_width[:h_sz])), float(np.median(freq_scales)), 1e-300)
        m2_sc = max(float(np.max(data.moments.half_width[2 * h_sz :])), float(np.median(freq_scales)), 1e-300)
        d_list.append(np.full(data.dim, 1.0 / math.sqrt(m0_sc), dtype=np.float64))
        d_list.append(np.full(data.dim, 1.0 / math.sqrt(m2_sc), dtype=np.float64))
    d_bal = np.concatenate(d_list)
    P_bal = _sym((d_bal[:, None] * P_proj) * d_bal[None, :])
    bal_eigs, bal_vecs = eigh(P_bal)
    for ev, u_vec in zip(bal_eigs, bal_vecs.T, strict=True):
        if float(ev) < 0.0:
            v_pull = d_bal * u_vec
            v_norm = float(np.linalg.norm(v_pull))
            if v_norm > 0.0:
                v_pull = v_pull / v_norm
                dir_infeas = _independent_dual_lower_bound(
                    v_pull[:, None], data, L, y_eval=y_proj, m_eval=m_proj
                )
                if dir_infeas > max_dir_infeas:
                    max_dir_infeas = dir_infeas

    # Also check every principal d x d frequency block (and 2d x 2d moment Hankel block):
    # a single-frequency negative eigenvector cannot be masked by large std at another frequency!
    for k in range(data.n_freq):
        sl_b = slice(k * data.dim, (k + 1) * data.dim)
        b_eigs, b_vecs = eigh(_sym(P_proj[sl_b, sl_b]))
        for ev, u_b in zip(b_eigs, b_vecs.T, strict=True):
            if float(ev) < 0.0:
                v_blk = np.zeros(sz, dtype=np.complex128)
                v_blk[sl_b] = u_b
                dir_infeas = _independent_dual_lower_bound(
                    v_blk[:, None], data, L, y_eval=y_proj, m_eval=m_proj
                )
                if dir_infeas > max_dir_infeas:
                    max_dir_infeas = dir_infeas
    if has_mom:
        sl_m = slice(sz - 2 * data.dim, sz)
        b_eigs, b_vecs = eigh(_sym(P_proj[sl_m, sl_m]))
        for ev, u_b in zip(b_eigs, b_vecs.T, strict=True):
            if float(ev) < 0.0:
                v_blk = np.zeros(sz, dtype=np.complex128)
                v_blk[sl_m] = u_b
                dir_infeas = _independent_dual_lower_bound(
                    v_blk[:, None], data, L, y_eval=y_proj, m_eval=m_proj
                )
                if dir_infeas > max_dir_infeas:
                    max_dir_infeas = dir_infeas

    # Constructive primal-feasibility witness (Proposition 2 + Higham backward-error safety):
    # Requiring float64 Cholesky on P_w - margin_pd * I (margin_pd = 64 * n * eps * ||P_w||_F)
    # guarantees exact infinite-precision strict positive definiteness even for sub-ULP
    # determinants under extreme uncertainty heterogeneity!
    gamma_primal_witness: float | None = None
    y_primal_witness: NDArray[np.float64] | None = None
    m_primal_witness: NDArray[np.float64] | None = None
    witness_t_mix: float | None = None
    eps_f64 = float(np.finfo(np.float64).eps)
    for t_w in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        y_w = y_proj if t_w == 0.0 else (1.0 - t_w) * y_proj + t_w * y_ref
        if has_mom:
            assert m_proj is not None and m_ref is not None and data.moments is not None
            m_w: NDArray[np.float64] | None = m_proj if t_w == 0.0 else (1.0 - t_w) * m_proj + t_w * m_ref
            lo_m = data.moments.low
            hi_m = data.moments.high
            hw_m = data.moments.half_width
            tol_m = np.where(hw_m == 0.0, 1e-12 * np.maximum(1.0, np.abs(lo_m)), 0.0)
            if np.any(m_w < lo_m - tol_m) or np.any(m_w > hi_m + tol_m):
                continue
        else:
            m_w = None
        P_w = build_pick_matrix(data.freqs, y_w, data.dim, m_w)
        p_frob = float(np.linalg.norm(P_w, ord="fro"))
        margin_pd = 4.0 * sz * eps_f64 * p_frob
        if p_frob == 0.0:
            continue
        try:
            cho_factor(P_w - margin_pd * np.eye(sz, dtype=np.complex128), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue
        z_w = np.linalg.solve(L, y_w - data.y)
        gamma_primal_witness = float(np.linalg.norm(z_w)) / data.chi
        y_primal_witness = y_w
        m_primal_witness = m_w
        witness_t_mix = t_w
        break

    signed_gap = gamma_num - gamma_dual_lb
    primal_witness_close = bool(
        gamma_primal_witness is not None
        and (gamma_primal_witness - gamma_num) <= max(1e-3, 1e-2 * gamma_num)
    )
    primal_feasible = bool(
        max_dir_infeas <= 1e-4
        and scaled_min >= -1e-6 * max(1.0, float(np.max(np.abs(P_scaled))))
        and max_m_viol <= 1e-6
    )

    diagnostics = {
        "whitening_scale": whitening_scale,
        "problem_scale": alpha,
        "pick_min_eig_proj": p_min,
        "max_directional_infeasibility": max_dir_infeas,
        "gamma_primal_witness": gamma_primal_witness,
        "primal_witness_t_mix": witness_t_mix,
        "primal_witness_close": primal_witness_close,
        "scaled_pick_min_eig": scaled_min,
        "dual_real_min_eig": z_min,
        "dual_complex_min_eig": w_min,
        "complementarity": comp,
        "max_moment_violation": max_m_viol,
        "gamma_dual_lb_float": gamma_dual_lb,
        "duality_gap_signed": signed_gap,
        "primal_feasible": primal_feasible,
        "psd_dim": n_psd,
        "n_vars": n_var,
    }

    return RawSDPSolution(
        gamma_num=gamma_num,
        gamma_dual_lb=gamma_dual_lb,
        gamma_primal_witness=gamma_primal_witness,
        y_primal_witness=y_primal_witness,
        m_primal_witness=m_primal_witness,
        primal_witness_close=primal_witness_close,
        primal_feasible=primal_feasible,
        z_opt=z_opt,
        y_proj=y_proj,
        m_proj=m_proj,
        dual_cols=dual_cols,
        whitening_T=T,
        y_ref=y_ref,
        m_ref=m_ref,
        solver_status=status_str,
        solve_sec=solve_sec,
        diagnostics=diagnostics,
    )


def realize_strictly_feasible_spectrum(
    data: MatsubaraData,
    raw: RawSDPSolution,
    *,
    safety_grid: tuple[float, ...] = (1e-8, 4e-8, 2e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    require_cholesky: bool = False,
    max_mix: float | None = None,
    baseline_gamma: float | None = None,
    max_extra_gamma: float | None = None,
) -> tuple[DiscreteSpectrum, list[list[str]], float, float]:
    """Mix raw SDP optimum slightly toward the strictly PD anchor to extract finite atoms."""
    scaled_min = float(raw.diagnostics["scaled_pick_min_eig"])
    max_m_viol = float(raw.diagnostics["max_moment_violation"])
    L = cholesky(data.cov, lower=True, check_finite=False)
    ref_gamma = raw.gamma_num if baseline_gamma is None else baseline_gamma

    last_exc: Exception | None = None
    for safety in safety_grid:
        t_mix = max(safety, -2.0 * scaled_min)
        if data.moments is not None:
            t_mix = max(t_mix, max_m_viol + safety)
        t_mix = min(1.0, t_mix)
        if max_mix is not None and t_mix > max_mix:
            continue
        y_mix = (1.0 - t_mix) * raw.y_proj + t_mix * raw.y_ref
        if data.moments is not None:
            assert raw.m_proj is not None and raw.m_ref is not None
            m_mix = (1.0 - t_mix) * raw.m_proj + t_mix * raw.m_ref
        else:
            m_mix = None
        try:
            spec, rat_atoms = extract_discrete_spectrum(data.freqs, y_mix, data.dim, m_mix)
            y_spec = pack_H_series(spec.evaluate_H(data.freqs))
            if require_cholesky:
                m_spec_vec: NDArray[np.float64] | None = None
                if data.moments is not None:
                    sm0, sm1, sm2 = spec.evaluate_moments()
                    m_spec_vec = np.concatenate(
                        [pack_hermitian(sm0), pack_hermitian(sm1), pack_hermitian(sm2)]
                    )
                P_spec = build_pick_matrix(data.freqs, y_spec, data.dim, m_spec_vec)
                cho_factor(P_spec, lower=True, check_finite=False)
            z_spec = np.linalg.solve(L, y_spec - data.y)
            gamma_realized = float(np.linalg.norm(z_spec)) / data.chi
            if max_extra_gamma is not None and (gamma_realized - ref_gamma) > max_extra_gamma:
                last_exc = SolverFailedError(
                    f"Strict realization at t_mix={t_mix:.2e} displaced gamma to {gamma_realized:.4f} "
                    f"(baseline {ref_gamma:.4f}, excess {gamma_realized - ref_gamma:.3e} > {max_extra_gamma:.3e})"
                )
                continue
            return spec, rat_atoms, t_mix, gamma_realized
        except (np.linalg.LinAlgError, ValueError, SolverFailedError) as exc:
            last_exc = exc
            continue
    raise SolverFailedError(f"Failed to realize discrete causal spectrum: {last_exc}") from last_exc
