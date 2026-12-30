"""Coordinate conventions and exact linear transforms for Matsubara Green's functions.

Physical convention (fermionic Green's function, -G is Herglotz):
    G(z) = int dA(x) / (z - x),    A finite d x d Hermitian PSD matrix measure on R.
At positive imaginary frequencies z = i * s (s > 0):
    H(s) = i * G(i * s) = int dA(x) / (s + i * x) = U(s) + i * V(s),
where U(s) = (H(s) + H(s)^H) / 2 and V(s) = (H(s) - H(s)^H) / (2i) are Hermitian d x d.

Canonical real packing of a Hermitian d x d matrix M (length d^2):
    [M_{00}, ..., M_{d-1,d-1}, Re M_{01}, Im M_{01}, Re M_{02}, Im M_{02}, ..., Im M_{d-2,d-1}]
Per-frequency canonical packing (length 2 * d^2):
    [pack_hermitian(U_s), pack_hermitian(V_s)].
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .exceptions import ContractError


def upper_pairs(dim: int) -> list[tuple[int, int]]:
    """Lexicographic upper-triangular index pairs (i, j) with 0 <= i < j < dim."""
    return [(i, j) for i in range(dim) for j in range(i + 1, dim)]


def pack_hermitian(mat: NDArray[np.complex128] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Pack a Hermitian (d, d) matrix into its canonical d^2 real coordinates."""
    arr = np.asarray(mat, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ContractError(f"Expected square matrix (d, d), got shape {arr.shape}")
    d = arr.shape[0]
    h = 0.5 * (arr + arr.conj().T)
    out = np.empty(d * d, dtype=np.float64)
    out[:d] = np.real(np.diag(h))
    idx = d
    for i, j in upper_pairs(d):
        out[idx] = float(h[i, j].real)
        out[idx + 1] = float(h[i, j].imag)
        idx += 2
    return out


def unpack_hermitian(vec: NDArray[np.float64], dim: int) -> NDArray[np.complex128]:
    """Unpack canonical d^2 real coordinates into a Hermitian (d, d) complex matrix."""
    v = np.asarray(vec, dtype=np.float64)
    if v.shape != (dim * dim,):
        raise ContractError(f"Expected vector of length {dim * dim}, got shape {v.shape}")
    mat = np.diag(v[:dim].astype(np.complex128))
    idx = dim
    for i, j in upper_pairs(dim):
        val = complex(float(v[idx]), float(v[idx + 1]))
        mat[i, j] = val
        mat[j, i] = val.conjugate()
        idx += 2
    return mat


def split_hermitian(mat: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Decompose a general complex matrix H into Hermitian U, V with H = U + i V."""
    h = np.asarray(mat, dtype=np.complex128)
    u = 0.5 * (h + h.conj().T)
    v = (h - h.conj().T) / (2.0j)
    return u, v


def pack_H_series(H: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Pack H(s) of shape (N, d, d) into canonical vector of length 2 * N * d^2."""
    arr = np.asarray(H, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[:, None, None]
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ContractError(f"Expected H of shape (N,) or (N, d, d), got {arr.shape}")
    n_freq, d, _ = arr.shape
    h_sz = d * d
    out = np.empty(2 * n_freq * h_sz, dtype=np.float64)
    for k in range(n_freq):
        u, v = split_hermitian(arr[k])
        base = 2 * k * h_sz
        out[base : base + h_sz] = pack_hermitian(u)
        out[base + h_sz : base + 2 * h_sz] = pack_hermitian(v)
    return out


def unpack_H_series(y: NDArray[np.float64], n_freq: int, dim: int) -> NDArray[np.complex128]:
    """Unpack canonical vector of length 2 * N * d^2 into H(s) of shape (N, d, d)."""
    vec = np.asarray(y, dtype=np.float64)
    h_sz = dim * dim
    expected = 2 * n_freq * h_sz
    if vec.shape != (expected,):
        raise ContractError(f"Expected canonical vector of length {expected}, got shape {vec.shape}")
    out = np.empty((n_freq, dim, dim), dtype=np.complex128)
    for k in range(n_freq):
        base = 2 * k * h_sz
        u = unpack_hermitian(vec[base : base + h_sz], dim)
        v = unpack_hermitian(vec[base + h_sz : base + 2 * h_sz], dim)
        out[k] = u + 1j * v
    return out


def pack_greens_series(G: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Pack fermionic Matsubara G(i*s) of shape (N,) or (N, d, d) via H = i * G."""
    return pack_H_series(1j * np.asarray(G, dtype=np.complex128))


def unpack_greens_series(y: NDArray[np.float64], n_freq: int, dim: int) -> NDArray[np.complex128]:
    """Unpack canonical vector into fermionic Matsubara G(i*s) = -i * H(s), shape (N, d, d)."""
    return -1j * unpack_H_series(y, n_freq, dim)


def greens_block_to_canonical_matrix(dim: int) -> NDArray[np.float64]:
    """Exact (2*d^2, 2*d^2) bijection mapping [Re G.ravel(), Im G.ravel()] -> [pack(U), pack(V)].

    For H = i * G = -Im(G) + i * Re(G):
      U = (H + H^H)/2,  V = (H - H^H)/(2i).
    The matrix T satisfies:
      T @ np.concatenate([G.real.ravel(), G.imag.ravel()]) == pack_greens_series(G[None])
    and transforms raw (Re G, Im G) covariance via Sigma_canon = T @ Sigma_G @ T.T.
    """
    h_sz = dim * dim
    t_mat = np.zeros((2 * h_sz, 2 * h_sz), dtype=np.float64)

    def re_idx(r: int, c: int) -> int:
        return r * dim + c

    def im_idx(r: int, c: int) -> int:
        return h_sz + r * dim + c

    # U block (rows 0 .. h_sz - 1)
    for k in range(dim):
        t_mat[k, im_idx(k, k)] = -1.0
    row = dim
    for k, m in upper_pairs(dim):
        # Re U_km = -0.5 * (Im G_km + Im G_mk)
        t_mat[row, im_idx(k, m)] = -0.5
        t_mat[row, im_idx(m, k)] = -0.5
        # Im U_km = 0.5 * (Re G_km - Re G_mk)
        t_mat[row + 1, re_idx(k, m)] = 0.5
        t_mat[row + 1, re_idx(m, k)] = -0.5
        row += 2

    # V block (rows h_sz .. 2*h_sz - 1)
    for k in range(dim):
        t_mat[h_sz + k, re_idx(k, k)] = 1.0
    row = h_sz + dim
    for k, m in upper_pairs(dim):
        # Re V_km = 0.5 * (Re G_km + Re G_mk)
        t_mat[row, re_idx(k, m)] = 0.5
        t_mat[row, re_idx(m, k)] = 0.5
        # Im V_km = 0.5 * (Im G_km - Im G_mk)
        t_mat[row + 1, im_idx(k, m)] = 0.5
        t_mat[row + 1, im_idx(m, k)] = -0.5
        row += 2

    return t_mat


def greens_to_canonical_transform(n_freq: int, dim: int) -> NDArray[np.float64]:
    """Block-diagonal (2*N*d^2, 2*N*d^2) transform from per-freq [Re G, Im G] to canonical [U, V]."""
    block = greens_block_to_canonical_matrix(dim)
    b = block.shape[0]
    out = np.zeros((n_freq * b, n_freq * b), dtype=np.float64)
    for k in range(n_freq):
        sl = slice(k * b, (k + 1) * b)
        out[sl, sl] = block
    return out


def build_pick_matrix(
    freqs: NDArray[np.float64],
    y: NDArray[np.float64],
    dim: int,
    moments_vec: NDArray[np.float64] | None = None,
) -> NDArray[np.complex128]:
    """Assemble the Hermitian Pick (or Pick + M0, M1, M2) Gram matrix P(y, m).

    Builds directly from Hermitian components (U_s, V_s) via
        P_{ij} = ((U_i + U_j) + i * (V_i - V_j)) / (s_i + s_j)
    so large V_s components cannot cancel small U_s components in float64 (especially on
    the diagonal block P_{ii} = U_i / s_i).
    """
    n_freq = len(freqs)
    h_sz = dim * dim
    vec = np.asarray(y, dtype=np.float64)
    expected = 2 * n_freq * h_sz
    if vec.shape != (expected,):
        raise ContractError(f"Expected canonical vector of length {expected}, got shape {vec.shape}")
    U_list = [unpack_hermitian(vec[2 * k * h_sz : (2 * k + 1) * h_sz], dim) for k in range(n_freq)]
    V_list = [unpack_hermitian(vec[(2 * k + 1) * h_sz : (2 * k + 2) * h_sz], dim) for k in range(n_freq)]

    has_mom = moments_vec is not None
    sz = dim * (n_freq + (2 if has_mom else 0))
    P = np.zeros((sz, sz), dtype=np.complex128)

    for i in range(n_freq):
        si = float(freqs[i])
        ri = slice(dim * i, dim * (i + 1))
        P[ri, ri] = U_list[i] / si
        for j in range(i + 1, n_freq):
            sj = float(freqs[j])
            cj = slice(dim * j, dim * (j + 1))
            blk = ((U_list[i] + U_list[j]) + 1j * (V_list[i] - V_list[j])) / (si + sj)
            P[ri, cj] = blk
            P[cj, ri] = blk.conj().T

    if has_mom:
        mv = np.asarray(moments_vec, dtype=np.float64)
        if mv.shape != (3 * h_sz,):
            raise ContractError(f"Expected moments vector of length {3 * h_sz}, got {mv.shape}")
        m0 = unpack_hermitian(mv[:h_sz], dim)
        m1 = unpack_hermitian(mv[h_sz : 2 * h_sz], dim)
        m2 = unpack_hermitian(mv[2 * h_sz :], dim)
        P[-2 * dim :, -2 * dim :] = np.block([[m0, m1], [m1, m2]])
        for i in range(n_freq):
            si = float(freqs[i])
            ri = slice(dim * i, dim * (i + 1))
            Hi = U_list[i] + 1j * V_list[i]
            # P_{i, x} = i*(s_i*(U_i + i V_i) - M0) = (-s_i V_i) + i*(s_i U_i - M0)
            px = (-si * V_list[i]) + 1j * (si * U_list[i] - m0)
            block = np.hstack([Hi, px])
            P[ri, -2 * dim :] = block
            P[-2 * dim :, ri] = block.conj().T

    return 0.5 * (P + P.conj().T)
