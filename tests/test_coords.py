"""Tests for coordinate packing, G <-> H bijection, covariance congruence, and fast whitened basis."""

from __future__ import annotations

import numpy as np
import pytest

from greencert.coords import (
    build_pick_matrix,
    greens_block_to_canonical_matrix,
    greens_to_canonical_transform,
    pack_greens_series,
    pack_H_series,
    pack_hermitian,
    unpack_greens_series,
    unpack_H_series,
    unpack_hermitian,
)
from greencert.sdp_clarabel import _build_whitened_basis_svec, _realify, _svec_indices, _sym


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_hermitian_pack_roundtrip(dim: int) -> None:
    rng = np.random.default_rng(100 + dim)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    H = 0.5 * (A + A.conj().T)
    vec = pack_hermitian(H)
    assert vec.shape == (dim * dim,)
    np.testing.assert_allclose(unpack_hermitian(vec, dim), H, atol=1e-15)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_greens_linear_bijection_non_hermitian(dim: int) -> None:
    """T @ [Re G, Im G] == pack_greens_series(G) must hold for arbitrary noisy complex G."""
    rng = np.random.default_rng(200 + dim)
    n_freq = 4
    G = rng.normal(size=(n_freq, dim, dim)) + 1j * rng.normal(size=(n_freq, dim, dim))
    y_direct = pack_greens_series(G)

    raw_vec = np.concatenate(
        [np.concatenate([G[k].real.ravel(), G[k].imag.ravel()]) for k in range(n_freq)]
    )
    T = greens_to_canonical_transform(n_freq, dim)
    y_linear = T @ raw_vec
    np.testing.assert_allclose(y_linear, y_direct, atol=1e-14)

    # Bijectivity check
    T_block = greens_block_to_canonical_matrix(dim)
    assert abs(np.linalg.det(T_block)) > 1e-6

    G_back = unpack_greens_series(y_direct, n_freq, dim)
    np.testing.assert_allclose(G_back, G, atol=1e-14)

    H = 1j * G
    np.testing.assert_allclose(unpack_H_series(pack_H_series(H), n_freq, dim), H, atol=1e-14)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("has_mom", [False, True])
def test_fast_whitened_basis_matches_bruteforce(dim: int, has_mom: bool) -> None:
    """Verify rank-d whitened basis matches brute-force T @ P(e_r) @ T^H to machine precision."""
    rng = np.random.default_rng(300 + 10 * dim + int(has_mom))
    freqs = np.array([0.5, 1.5, 2.75], dtype=np.float64)
    n_freq = len(freqs)
    sz = dim * (n_freq + (2 if has_mom else 0))
    T = rng.normal(size=(sz, sz)) + 1j * rng.normal(size=(sz, sz))

    B_data, B_mom = _build_whitened_basis_svec(freqs, dim, T, has_mom)
    rows, cols, scale = _svec_indices(2 * sz)

    dof = 2 * n_freq * dim * dim
    zeros_m = np.zeros(3 * dim * dim) if has_mom else None
    for r in range(dof):
        e = np.zeros(dof)
        e[r] = 1.0
        P_r = build_pick_matrix(freqs, e, dim, zeros_m)
        R_r = _realify(_sym(T @ P_r @ T.conj().T))
        expected = R_r[rows, cols] * scale
        np.testing.assert_allclose(B_data[:, r], expected, atol=1e-12, rtol=1e-12)

    if has_mom:
        assert B_mom is not None
        zeros_y = np.zeros(dof)
        for m_idx in range(3 * dim * dim):
            em = np.zeros(3 * dim * dim)
            em[m_idx] = 1.0
            P_m = build_pick_matrix(freqs, zeros_y, dim, em)
            R_m = _realify(_sym(T @ P_m @ T.conj().T))
            expected = R_m[rows, cols] * scale
            np.testing.assert_allclose(B_mom[:, m_idx], expected, atol=1e-12, rtol=1e-12)
