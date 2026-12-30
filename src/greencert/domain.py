"""Domain data structures and validated constructors for greencert."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2 as chi2_dist
from scipy.stats import f as f_dist

from .coords import (
    greens_to_canonical_transform,
    pack_greens_series,
    pack_hermitian,
    unpack_greens_series,
    unpack_H_series,
    unpack_hermitian,
)
from .exceptions import ContractError

AuditStatus = Literal["compatible", "falsified", "indeterminate"]
CalibrationMode = Literal["auto", "hotelling", "chi2"]


def _freeze_array(arr: NDArray[Any]) -> NDArray[Any]:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _readonly_copy(arr: NDArray[Any]) -> NDArray[Any]:
    """Return a defensive read-only copy so caller setflags(write=True) cannot mutate internal state."""
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _validate_positive_definite(cov: NDArray[np.float64], name: str = "cov") -> NDArray[np.float64]:
    """Validate symmetry (scale-relative) and strict positive definiteness."""
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ContractError(f"{name} must be a non-empty square matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ContractError(f"{name} contains non-finite entries")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        raise ContractError(f"{name} must be strictly positive definite (matrix is identically zero)")
    asym = float(np.max(np.abs(arr - arr.T)))
    if asym > 1e-10 * scale:
        raise ContractError(
            f"{name} is not symmetric (max |A - A.T| = {asym:.3e}, relative = {asym / scale:.3e})"
        )
    sym = 0.5 * (arr + arr.T)
    try:
        cho_factor(sym, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        min_ev = float(np.linalg.eigvalsh(sym)[0])
        raise ContractError(
            f"{name} must be strictly positive definite (min eigenvalue = {min_ev:.3e}). "
            "If estimated from fewer bins than data coordinates, select fewer frequencies first "
            "or explicitly choose covariance='diagonal'."
        ) from exc
    return sym


def _default_chi2(dof: int, confidence: float) -> float:
    if not (0.0 < confidence < 1.0):
        raise ContractError(f"confidence must lie strictly in (0, 1), got {confidence}")
    return float(chi2_dist.ppf(confidence, df=dof))


def _hotelling_t2(dof: int, n_bins: int, confidence: float) -> float:
    """Exact finite-sample Hotelling T^2 quantile for M independent Gaussian bins of dimension D."""
    if not (0.0 < confidence < 1.0):
        raise ContractError(f"confidence must lie strictly in (0, 1), got {confidence}")
    if n_bins <= dof:
        raise ContractError(f"Hotelling T^2 requires n_bins ({n_bins}) > dof ({dof})")
    f_q = float(f_dist.ppf(confidence, dfn=dof, dfd=n_bins - dof))
    return float(dof * (n_bins - 1) / (n_bins - dof) * f_q)


def _coerce_hermitian_matrix(val: ArrayLike, dim: int, name: str) -> NDArray[np.complex128]:
    arr = np.asarray(val, dtype=np.complex128)
    if dim == 1 and arr.ndim == 0:
        arr = arr.reshape(1, 1)
    if arr.shape != (dim, dim):
        raise ContractError(f"{name} must have shape ({dim}, {dim}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ContractError(f"{name} contains non-finite entries")
    scale = float(np.max(np.abs(arr)))
    if scale > 0.0:
        asym = float(np.max(np.abs(arr - arr.conj().T)))
        if asym > 1e-10 * scale:
            raise ContractError(
                f"{name} must be Hermitian (max |M - M^H| = {asym:.3e}, relative = {asym / scale:.3e})"
            )
    return 0.5 * (arr + arr.conj().T)


def _broadcast_std(val: ArrayLike, n_freq: int, dim: int, name: str) -> NDArray[np.float64]:
    """Strictly validate and expand standard error input: scalar, (N,), or (N, d, d)."""
    raw = np.asarray(val)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_:
        raise ContractError(f"{name} must be real-valued numeric, got dtype {raw.dtype}")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full((n_freq, dim, dim), float(arr), dtype=np.float64)
    elif arr.ndim == 1 and arr.shape == (n_freq,):
        out = np.broadcast_to(arr[:, None, None], (n_freq, dim, dim)).copy()
    elif arr.ndim == 3 and arr.shape == (n_freq, dim, dim):
        out = arr.copy()
    else:
        raise ContractError(
            f"{name} must be a scalar, shape ({n_freq},), or shape ({n_freq}, {dim}, {dim}); "
            f"got shape {arr.shape}"
        )
    if not np.all(np.isfinite(out)) or np.any(out <= 0.0):
        raise ContractError(f"{name} must contain only strictly positive finite values")
    return out


def _canonicalize_rational_source(raw: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize only recognized rational instance fields."""
    out: dict[str, Any] = {
        "dim": int(raw["dim"]),
        "freq": [str(Fraction(v)) for v in raw["freq"]],
        "y": [str(Fraction(v)) for v in raw["y"]],
        "cov": [[str(Fraction(v)) for v in row] for row in raw["cov"]],
        "chi2": str(Fraction(raw["chi2"])),
    }
    if "moments" in raw and raw["moments"] is not None:
        out["moments"] = [[str(Fraction(p[0])), str(Fraction(p[1]))] for p in raw["moments"]]
    return out


def _rational_matches_numerical(
    rs: dict[str, Any],
    dim: int,
    freqs: NDArray[np.float64],
    y: NDArray[np.float64],
    cov: NDArray[np.float64],
    chi2: float,
    moments: MomentBox | None,
) -> bool:
    """Require bit-for-bit float64 agreement between rational snapshot and numerical fields."""
    if int(rs.get("dim", -1)) != dim:
        return False
    try:
        f_r = np.array([float(Fraction(v)) for v in rs["freq"]], dtype=np.float64)
        y_r = np.array([float(Fraction(v)) for v in rs["y"]], dtype=np.float64)
        c_r = np.array([[float(Fraction(v)) for v in row] for row in rs["cov"]], dtype=np.float64)
        q_r = float(Fraction(rs["chi2"]))
    except Exception:
        return False
    if not (
        np.array_equal(f_r, freqs)
        and np.array_equal(y_r, y)
        and np.array_equal(c_r, cov)
        and q_r == chi2
    ):
        return False
    has_mom_r = "moments" in rs and rs["moments"] is not None
    if has_mom_r != (moments is not None):
        return False
    if has_mom_r and moments is not None:
        try:
            rs_pairs = tuple((str(Fraction(p[0])), str(Fraction(p[1]))) for p in rs["moments"])
            lo_r = np.array([float(Fraction(a)) for a, _ in rs_pairs], dtype=np.float64)
            hi_r = np.array([float(Fraction(b)) for _, b in rs_pairs], dtype=np.float64)
        except Exception:
            return False
        if moments.rational_intervals is not None:
            if rs_pairs != moments.rational_intervals:
                return False
        else:
            # Float-only replacement MomentBox: invalidate if exact rational strings differ from float repr
            float_pairs = tuple(
                (str(Fraction(repr(float(a)))), str(Fraction(repr(float(b)))))
                for a, b in zip(moments.low, moments.high, strict=True)
            )
            if rs_pairs != float_pairs:
                return False
        if not (np.array_equal(lo_r, moments.low) and np.array_equal(hi_r, moments.high)):
            return False
    return True


@dataclass(frozen=True)
class MomentBox:
    """Immutable coordinate-wise interval constraints on spectral moments M_0, M_1, M_2."""

    dim: int
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    rational_intervals: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        if type(self.dim) is not int or self.dim < 1:
            raise ContractError(f"dim must be a positive integer, got {self.dim!r}")
        lo_raw = np.asarray(object.__getattribute__(self, "low"))
        hi_raw = np.asarray(object.__getattribute__(self, "high"))
        if np.iscomplexobj(lo_raw) or np.iscomplexobj(hi_raw):
            raise ContractError("MomentBox bounds must be real-valued")
        lo = np.asarray(lo_raw, dtype=np.float64)
        hi = np.asarray(hi_raw, dtype=np.float64)
        expected = 3 * self.dim * self.dim
        if lo.shape != (expected,) or hi.shape != (expected,):
            raise ContractError(
                f"MomentBox bounds must have length {expected}, got {lo.shape} and {hi.shape}"
            )
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ContractError("MomentBox contains non-finite bounds")
        if np.any(lo > hi):
            raise ContractError("MomentBox has empty interval (low > high)")
        object.__setattr__(self, "low", _freeze_array(lo))
        object.__setattr__(self, "high", _freeze_array(hi))
        rat = object.__getattribute__(self, "rational_intervals")
        if rat is not None:
            if len(rat) != expected:
                raise ContractError(
                    f"rational_intervals must have length {expected}, got {len(rat)}"
                )
            norm_list: list[tuple[str, str]] = []
            for idx_r, pair in enumerate(rat):
                qa, qb = Fraction(pair[0]), Fraction(pair[1])
                if qa > qb:
                    raise ContractError(
                        f"Empty rational moment interval at index {idx_r}: {qa} > {qb}"
                    )
                norm_list.append((str(qa), str(qb)))
            norm = tuple(norm_list)
            lo_r = np.array([float(Fraction(a)) for a, _ in norm], dtype=np.float64)
            hi_r = np.array([float(Fraction(b)) for _, b in norm], dtype=np.float64)
            if not (np.array_equal(lo_r, lo) and np.array_equal(hi_r, hi)):
                raise ContractError(
                    "rational_intervals do not match numerical low/high bounds exactly"
                )
            object.__setattr__(self, "rational_intervals", norm)

    def __getattribute__(self, name: str) -> Any:
        val = object.__getattribute__(self, name)
        if name in ("low", "high") and isinstance(val, np.ndarray):
            return _readonly_copy(val)
        return val

    @property
    def center(self) -> NDArray[np.float64]:
        lo = object.__getattribute__(self, "low")
        hi = object.__getattribute__(self, "high")
        return _freeze_array(0.5 * (lo + hi))

    @property
    def half_width(self) -> NDArray[np.float64]:
        lo = object.__getattribute__(self, "low")
        hi = object.__getattribute__(self, "high")
        return _freeze_array(0.5 * (hi - lo))

    @property
    def has_strictly_positive_widths(self) -> bool:
        lo = object.__getattribute__(self, "low")
        hi = object.__getattribute__(self, "high")
        return bool(np.all(hi > lo))

    def center_matrices(
        self,
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
        h = self.dim * self.dim
        c = self.center
        return (
            unpack_hermitian(c[:h], self.dim),
            unpack_hermitian(c[h : 2 * h], self.dim),
            unpack_hermitian(c[2 * h :], self.dim),
        )

    @classmethod
    def from_matrices(
        cls,
        m0: ArrayLike,
        m1: ArrayLike,
        m2: ArrayLike,
        *,
        half_width: float | tuple[float, float, float] | ArrayLike = 0.0,
    ) -> MomentBox:
        """Build a MomentBox from Hermitian matrices (M0, M1, M2) and half-widths."""
        arr0 = np.asarray(m0)
        dim = 1 if arr0.ndim == 0 else int(arr0.shape[0])
        h0 = _coerce_hermitian_matrix(m0, dim, "m0")
        h1 = _coerce_hermitian_matrix(m1, dim, "m1")
        h2 = _coerce_hermitian_matrix(m2, dim, "m2")
        center = np.concatenate([pack_hermitian(h0), pack_hermitian(h1), pack_hermitian(h2)])

        h_sz = dim * dim
        hw_raw = np.asarray(half_width)
        if np.iscomplexobj(hw_raw) or hw_raw.dtype == np.bool_:
            raise ContractError("half_width must be real-valued numeric")
        hw = np.asarray(hw_raw, dtype=np.float64)
        if hw.ndim == 0:
            w = np.full(3 * h_sz, float(hw), dtype=np.float64)
        elif hw.shape == (3,):
            w = np.concatenate([np.full(h_sz, float(hw[k]), dtype=np.float64) for k in range(3)])
        elif hw.shape == (3 * h_sz,):
            w = hw.copy()
        else:
            raise ContractError(
                f"half_width must be scalar, length-3, or length-{3 * h_sz}, got shape {hw.shape}"
            )
        if np.any(w < 0.0) or not np.all(np.isfinite(w)):
            raise ContractError("half_width must be finite and nonnegative")
        return cls(dim=dim, low=center - w, high=center + w)

    @classmethod
    def from_canonical_intervals(
        cls,
        intervals: list[tuple[float | str, float | str]] | ArrayLike,
        dim: int,
    ) -> MomentBox:
        """Build a MomentBox from explicit (low, high) pairs in canonical packing order."""
        if isinstance(intervals, (str, bytes, dict)):
            raise ContractError("intervals must be a sequence of [low, high] pairs")
        raw = list(intervals)  # type: ignore[arg-type]
        expected = 3 * dim * dim
        if len(raw) != expected:
            raise ContractError(f"Expected {expected} moment intervals, got {len(raw)}")
        lo = np.empty(expected, dtype=np.float64)
        hi = np.empty(expected, dtype=np.float64)
        rat_pairs: list[tuple[str, str]] = []
        all_rational = True
        for i, pair in enumerate(raw):
            if isinstance(pair, (str, bytes, dict)) or len(pair) != 2:
                raise ContractError(f"Moment interval {i} must be a 2-element [low, high] sequence")
            a, b = pair[0], pair[1]
            if (
                isinstance(a, (str, int))
                and isinstance(b, (str, int))
                and type(a) is not bool
                and type(b) is not bool
            ):
                qa, qb = Fraction(a), Fraction(b)
                if qa > qb:
                    raise ContractError(f"Empty rational moment interval at index {i}: {a} > {b}")
                lo[i], hi[i] = float(qa), float(qb)
                rat_pairs.append((str(qa), str(qb)))
            else:
                if type(a) is bool or type(b) is bool:
                    raise ContractError(f"Boolean not allowed in moment interval {i}")
                all_rational = False
                lo[i], hi[i] = float(a), float(b)
        return cls(
            dim=dim,
            low=lo,
            high=hi,
            rational_intervals=tuple(rat_pairs) if all_rational else None,
        )


@dataclass(frozen=True)
class DiscreteSpectrum:
    """Immutable explicit finite-atom Hermitian PSD spectral measure sum_j A_j delta(x - x_j)."""

    positions: NDArray[np.float64]
    weights: NDArray[np.complex128]

    def __post_init__(self) -> None:
        pos_raw = np.asarray(object.__getattribute__(self, "positions"))
        if np.iscomplexobj(pos_raw) or pos_raw.dtype == np.bool_:
            raise ContractError(f"positions must be real-valued, got dtype {pos_raw.dtype}")
        pos = np.asarray(pos_raw, dtype=np.float64)
        if pos.ndim != 1 or len(pos) < 1 or not np.all(np.isfinite(pos)):
            raise ContractError("positions must be a non-empty finite 1D real array")

        wts = np.asarray(object.__getattribute__(self, "weights"), dtype=np.complex128)
        if wts.ndim != 3 or wts.shape[0] != len(pos) or wts.shape[1] != wts.shape[2] or wts.shape[1] < 1:
            raise ContractError(f"weights must have shape (K, d, d), got {wts.shape}")
        if not np.all(np.isfinite(wts)):
            raise ContractError("weights contain non-finite entries")

        cleaned = np.empty_like(wts)
        for k in range(len(pos)):
            w = wts[k]
            scale = float(np.max(np.abs(w)))
            if scale > 0.0:
                asym = float(np.max(np.abs(w - w.conj().T)))
                if asym > 1e-10 * scale:
                    raise ContractError(
                        f"Atom weight {k} is not Hermitian (relative asymmetry {asym / scale:.3e})"
                    )
            sym_w = 0.5 * (w + w.conj().T)
            min_ev = float(np.linalg.eigvalsh(sym_w)[0])
            if scale > 0.0 and min_ev < -1e-11 * scale:
                raise ContractError(
                    f"Atom weight {k} is not positive semidefinite (min eigenvalue = {min_ev:.3e})"
                )
            cleaned[k] = sym_w
        object.__setattr__(self, "positions", _freeze_array(pos))
        object.__setattr__(self, "weights", _freeze_array(cleaned))

    def __getattribute__(self, name: str) -> Any:
        val = object.__getattribute__(self, name)
        if name in ("positions", "weights") and isinstance(val, np.ndarray):
            return _readonly_copy(val)
        return val

    @property
    def dim(self) -> int:
        return int(object.__getattribute__(self, "weights").shape[1])

    @property
    def n_atoms(self) -> int:
        return int(len(object.__getattribute__(self, "positions")))

    @property
    def max_abs_position(self) -> float:
        return float(np.max(np.abs(object.__getattribute__(self, "positions"))))

    def evaluate_H(self, freqs: ArrayLike) -> NDArray[np.complex128]:
        """Evaluate H(s) = i*G(i*s) = sum_j A_j / (s + i * x_j) at positive freqs."""
        s = np.asarray(freqs, dtype=np.float64)
        pos = object.__getattribute__(self, "positions")
        wts = object.__getattribute__(self, "weights")
        kernel = 1.0 / (s[:, None] + 1j * pos[None, :])
        return np.einsum("nk,kij->nij", kernel, wts)

    def evaluate_greens(self, freqs: ArrayLike) -> NDArray[np.complex128]:
        """Evaluate fermionic Matsubara G(i*s) = -i * H(s)."""
        return -1j * self.evaluate_H(freqs)

    def evaluate_moments(
        self,
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
        """Evaluate spectral moments M_0, M_1, M_2."""
        x = object.__getattribute__(self, "positions")
        wts = object.__getattribute__(self, "weights")
        m0 = np.sum(wts, axis=0)
        m1 = np.einsum("k,kij->ij", x, wts)
        m2 = np.einsum("k,kij->ij", x * x, wts)
        return m0, m1, m2


@dataclass(frozen=True)
class MatsubaraData:
    """Validated immutable correlated Matsubara Green's function dataset on positive frequencies."""

    freqs: NDArray[np.float64]
    dim: int
    y: NDArray[np.float64]
    cov: NDArray[np.float64]
    chi2: float
    moments: MomentBox | None = None
    confidence: float | None = None
    covariance_mode: str = "custom"
    calibration: str = "explicit"
    n_bins: int | None = None
    rational_source: dict[str, Any] | None = field(default=None, repr=False)
    _rational_json: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        freqs_raw = np.asarray(object.__getattribute__(self, "freqs"))
        if np.iscomplexobj(freqs_raw) or freqs_raw.dtype == np.bool_:
            raise ContractError("freqs must be real-valued positive numbers")
        f = np.asarray(freqs_raw, dtype=np.float64)
        if f.ndim != 1 or len(f) < 1:
            raise ContractError("freqs must be a non-empty 1D array of positive frequencies")
        if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
            raise ContractError("All Matsubara frequencies must be strictly positive and finite")
        if len(np.unique(f)) != len(f):
            raise ContractError("Matsubara frequencies must be pairwise distinct")
        if type(self.dim) is not int or self.dim < 1:
            raise ContractError(f"dim must be a positive integer, got {self.dim!r}")

        expected_dof = 2 * len(f) * self.dim * self.dim
        yv = np.asarray(object.__getattribute__(self, "y"), dtype=np.float64)
        if yv.shape != (expected_dof,) or not np.all(np.isfinite(yv)):
            raise ContractError(f"y must be finite with length {expected_dof}, got shape {yv.shape}")
        cov_arr = _validate_positive_definite(
            np.asarray(object.__getattribute__(self, "cov"), dtype=np.float64), "cov"
        )
        if cov_arr.shape != (expected_dof, expected_dof):
            raise ContractError(
                f"cov must have shape ({expected_dof}, {expected_dof}), got {cov_arr.shape}"
            )
        chi2_f = float(self.chi2)
        if not (np.isfinite(chi2_f) and chi2_f > 0.0):
            raise ContractError(f"chi2 must be strictly positive and finite, got {self.chi2}")
        if self.moments is not None and self.moments.dim != self.dim:
            raise ContractError(
                f"MomentBox dim ({self.moments.dim}) does not match MatsubaraData dim ({self.dim})"
            )

        raw_rs = object.__getattribute__(self, "rational_source")
        raw_rj = object.__getattribute__(self, "_rational_json")
        rat_dict: dict[str, Any] | None = None
        if raw_rs is not None:
            rat_dict = _canonicalize_rational_source(raw_rs)
        elif raw_rj is not None:
            rat_dict = _canonicalize_rational_source(json.loads(raw_rj))

        # Require EXACT float64 agreement so stale snapshots (e.g. after dataclasses.replace) are invalidated
        if rat_dict is not None and not _rational_matches_numerical(
            rat_dict, self.dim, f, yv, cov_arr, chi2_f, self.moments
        ):
            rat_dict = None

        object.__setattr__(self, "freqs", _freeze_array(f))
        object.__setattr__(self, "y", _freeze_array(yv))
        object.__setattr__(self, "cov", _freeze_array(cov_arr))
        object.__setattr__(self, "chi2", chi2_f)
        # Never hold a mutable dict on the instance; always serialize via immutable JSON string
        object.__setattr__(self, "rational_source", None)
        object.__setattr__(
            self,
            "_rational_json",
            json.dumps(rat_dict, separators=(",", ":")) if rat_dict is not None else None,
        )

    def __getattribute__(self, name: str) -> Any:
        if name == "rational_source":
            rj = object.__getattribute__(self, "_rational_json")
            return json.loads(rj) if rj is not None else None
        val = object.__getattribute__(self, name)
        if name in ("freqs", "y", "cov") and isinstance(val, np.ndarray):
            return _readonly_copy(val)
        return val

    def get_rational_source(self) -> dict[str, Any] | None:
        """Return a fresh defensive copy of the canonical exact rational source if available."""
        return self.rational_source

    @property
    def n_freq(self) -> int:
        return int(len(object.__getattribute__(self, "freqs")))

    @property
    def dof(self) -> int:
        return int(len(object.__getattribute__(self, "y")))

    @property
    def chi(self) -> float:
        return float(np.sqrt(self.chi2))

    @property
    def H(self) -> NDArray[np.complex128]:
        """H(s) = i * G(i*s) with shape (N, d, d)."""
        return unpack_H_series(object.__getattribute__(self, "y"), self.n_freq, self.dim)

    @property
    def greens(self) -> NDArray[np.complex128]:
        """Fermionic Matsubara G(i*s) with shape (N, d, d)."""
        return unpack_greens_series(object.__getattribute__(self, "y"), self.n_freq, self.dim)

    @classmethod
    def from_greens(
        cls,
        freqs: ArrayLike,
        G: ArrayLike,
        cov: ArrayLike | None = None,
        *,
        std: ArrayLike | None = None,
        std_real: ArrayLike | None = None,
        std_imag: ArrayLike | None = None,
        cov_coords: Literal["greens", "canonical"] = "greens",
        chi2: float | None = None,
        confidence: float = 0.99,
        moments: MomentBox | None = None,
    ) -> MatsubaraData:
        """Construct from fermionic Matsubara G(i*omega_n) and covariance or standard errors."""
        f = np.asarray(freqs, dtype=np.float64)
        if f.ndim != 1 or len(f) < 1:
            raise ContractError("freqs must be a non-empty 1D array")
        g_arr = np.asarray(G, dtype=np.complex128)
        if g_arr.ndim == 1:
            g_arr = g_arr[:, None, None]
        if g_arr.ndim != 3 or g_arr.shape[0] != len(f) or g_arr.shape[1] != g_arr.shape[2]:
            raise ContractError(
                f"G must have shape ({len(f)},) or ({len(f)}, d, d), got {g_arr.shape}"
            )
        n_freq, dim, _ = g_arr.shape
        y = pack_greens_series(g_arr)
        dof = len(y)

        if cov is not None:
            if std is not None or std_real is not None or std_imag is not None:
                raise ContractError("Provide either cov or std/std_real/std_imag, not both")
            cov_arr = _validate_positive_definite(np.asarray(cov, dtype=np.float64), "cov")
            if cov_arr.shape != (dof, dof):
                raise ContractError(f"cov must have shape ({dof}, {dof}), got {cov_arr.shape}")
            if cov_coords == "greens":
                T = greens_to_canonical_transform(n_freq, dim)
                cov_canon = T @ cov_arr @ T.T
            elif cov_coords == "canonical":
                cov_canon = cov_arr
            else:
                raise ContractError(
                    f"cov_coords must be 'greens' or 'canonical', got {cov_coords!r}"
                )
            cov_mode = f"full_{cov_coords}"
        else:
            if std is not None and (std_real is not None or std_imag is not None):
                raise ContractError("Provide either std or (std_real, std_imag), not both")
            if std is not None:
                sr = _broadcast_std(std, n_freq, dim, "std")
                si = sr
            elif std_real is not None and std_imag is not None:
                sr = _broadcast_std(std_real, n_freq, dim, "std_real")
                si = _broadcast_std(std_imag, n_freq, dim, "std_imag")
            else:
                raise ContractError("Must provide cov, std, or both std_real and std_imag")
            var_blocks = [
                np.concatenate([sr[k].ravel() ** 2, si[k].ravel() ** 2]) for k in range(n_freq)
            ]
            cov_g = np.diag(np.concatenate(var_blocks))
            T = greens_to_canonical_transform(n_freq, dim)
            cov_canon = T @ cov_g @ T.T
            cov_mode = "diagonal_greens"

        used_conf: float | None = None
        if chi2 is None:
            chi2_val = _default_chi2(dof, confidence)
            used_conf = confidence
            cal = "chi2"
        else:
            chi2_val = float(chi2)
            cal = "explicit"

        return cls(
            freqs=f,
            dim=dim,
            y=y,
            cov=cov_canon,
            chi2=chi2_val,
            moments=moments,
            confidence=used_conf,
            covariance_mode=cov_mode,
            calibration=cal,
        )

    @classmethod
    def from_samples(
        cls,
        freqs: ArrayLike,
        G_samples: ArrayLike,
        *,
        chi2: float | None = None,
        confidence: float = 0.99,
        moments: MomentBox | None = None,
        covariance: Literal["full", "diagonal"] = "full",
        is_jackknife: bool = False,
        calibration: CalibrationMode = "auto",
    ) -> MatsubaraData:
        """Construct from M Monte Carlo / QMC bins or jackknife samples of G(i*omega_n)."""
        f = np.asarray(freqs, dtype=np.float64)
        if f.ndim != 1 or len(f) < 1:
            raise ContractError("freqs must be a non-empty 1D array")
        samples = np.asarray(G_samples, dtype=np.complex128)
        if samples.ndim == 2:
            samples = samples[:, :, None, None]
        if samples.ndim != 4 or samples.shape[1] != len(f) or samples.shape[2] != samples.shape[3]:
            raise ContractError(
                f"G_samples must have shape (M, {len(f)}) or (M, {len(f)}, d, d), got {samples.shape}"
            )
        m_bins, n_freq, dim, _ = samples.shape
        if m_bins < 2:
            raise ContractError(f"Need at least 2 bins/samples to estimate covariance, got {m_bins}")

        Y = np.vstack([pack_greens_series(samples[b]) for b in range(m_bins)])
        y_mean = np.mean(Y, axis=0)
        centered = Y - y_mean[None, :]
        dof = Y.shape[1]

        scale = (m_bins - 1.0) / m_bins if is_jackknife else 1.0 / (m_bins * (m_bins - 1.0))

        if covariance == "full":
            if m_bins <= dof:
                raise ContractError(
                    f"Full sample covariance over {dof} coordinates requires M > {dof} bins "
                    f"(got M = {m_bins}). Slice frequencies before calling from_samples(...) "
                    "or explicitly pass covariance='diagonal'."
                )
            cov_canon = scale * (centered.T @ centered)
            mode = "jackknife_full" if is_jackknife else "bins_full"
        elif covariance == "diagonal":
            var = scale * np.sum(centered * centered, axis=0)
            cov_canon = np.diag(var)
            mode = "jackknife_diagonal" if is_jackknife else "bins_diagonal"
        else:
            raise ContractError(f"covariance must be 'full' or 'diagonal', got {covariance!r}")

        used_conf: float | None = None
        if chi2 is not None:
            chi2_val = float(chi2)
            cal = "explicit"
        else:
            if calibration == "auto":
                cal = "hotelling" if (covariance == "full" and not is_jackknife) else "chi2"
            elif calibration in ("hotelling", "chi2"):
                cal = calibration
            else:
                raise ContractError(
                    f"calibration must be 'auto', 'hotelling', or 'chi2', got {calibration!r}"
                )
            if cal == "hotelling":
                if is_jackknife or covariance != "full":
                    raise ContractError(
                        "Hotelling T^2 calibration applies only to independent bins with covariance='full'"
                    )
                chi2_val = _hotelling_t2(dof, m_bins, confidence)
            else:
                chi2_val = _default_chi2(dof, confidence)
            used_conf = confidence

        return cls(
            freqs=f,
            dim=dim,
            y=y_mean,
            cov=cov_canon,
            chi2=chi2_val,
            moments=moments,
            confidence=used_conf,
            covariance_mode=mode,
            calibration=cal,
            n_bins=m_bins,
        )

    @classmethod
    def from_canonical(
        cls,
        freqs: ArrayLike,
        y: ArrayLike,
        cov: ArrayLike,
        *,
        dim: int,
        chi2: float | None = None,
        confidence: float = 0.99,
        moments: MomentBox | None = None,
    ) -> MatsubaraData:
        """Construct directly from canonical (U_s, V_s) coordinates and covariance."""
        f = np.asarray(freqs, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        used_conf: float | None = None
        if chi2 is None:
            chi2_val = _default_chi2(len(yv), confidence)
            used_conf = confidence
            cal = "chi2"
        else:
            chi2_val = float(chi2)
            cal = "explicit"
        return cls(
            freqs=f,
            dim=dim,
            y=yv,
            cov=np.asarray(cov, dtype=np.float64),
            chi2=chi2_val,
            moments=moments,
            confidence=used_conf,
            covariance_mode="canonical",
            calibration=cal,
        )

    @classmethod
    def from_json(cls, source: str | Path | dict[str, Any]) -> MatsubaraData:
        """Load from a JSON file or dict in canonical exact/float instance format."""
        if isinstance(source, (str, Path)):
            raw = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            raw = source
        if not isinstance(raw, dict):
            raise ContractError("JSON instance must be an object")
        for req in ("dim", "freq", "y", "cov", "chi2"):
            if req not in raw:
                raise ContractError(f"Missing required field {req!r} in JSON instance")

        raw_dim = raw["dim"]
        if type(raw_dim) is not int or raw_dim < 1:
            raise ContractError(f"dim must be a positive integer, got {raw_dim!r}")
        dim = raw_dim

        raw_freq = raw["freq"]
        raw_y = raw["y"]
        raw_cov = raw["cov"]
        raw_chi2 = raw["chi2"]
        if not (isinstance(raw_freq, list) and isinstance(raw_y, list) and isinstance(raw_cov, list)):
            raise ContractError("freq, y, and cov must be JSON arrays")
        if not all(isinstance(row, list) for row in raw_cov):
            raise ContractError("Each row of cov must be a JSON array")

        def _parse_num(val: Any) -> float:
            if type(val) is bool:
                raise ContractError("Boolean is not a valid numeric value")
            if isinstance(val, str):
                return float(Fraction(val))
            return float(val)

        freqs = np.array([_parse_num(v) for v in raw_freq], dtype=np.float64)
        y = np.array([_parse_num(v) for v in raw_y], dtype=np.float64)
        cov = np.array([[_parse_num(v) for v in row] for row in raw_cov], dtype=np.float64)
        chi2_val = _parse_num(raw_chi2)
        moments = None
        if "moments" in raw and raw["moments"] is not None:
            moments = MomentBox.from_canonical_intervals(raw["moments"], dim)

        def _is_exact_atom(x: Any) -> bool:
            return (type(x) is int) or isinstance(x, str)

        exact_ok = (
            all(_is_exact_atom(v) for v in raw_freq)
            and all(_is_exact_atom(v) for v in raw_y)
            and all(_is_exact_atom(v) for row in raw_cov for v in row)
            and _is_exact_atom(raw_chi2)
            and (moments is None or moments.rational_intervals is not None)
        )
        rat_src = _canonicalize_rational_source(raw) if exact_ok else None

        return cls(
            freqs=freqs,
            dim=dim,
            y=y,
            cov=cov,
            chi2=chi2_val,
            moments=moments,
            confidence=None,
            covariance_mode="json_canonical",
            calibration="explicit",
            rational_source=rat_src,
        )

    def select_nodes(self, indices: ArrayLike, *, chi2: float | None = None) -> MatsubaraData:
        """Restrict the dataset to a subset of Matsubara frequency indices."""
        if isinstance(indices, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in indices):
            raise ContractError("indices must contain integers only (booleans are not allowed)")
        if (
            isinstance(indices, np.ndarray)
            and indices.dtype == np.object_
            and any(isinstance(x, (bool, np.bool_)) for x in indices.flat)
        ):
            raise ContractError("indices must contain integers only (booleans are not allowed)")

        idx_raw = np.asarray(indices)
        if idx_raw.ndim != 1 or len(idx_raw) < 1:
            raise ContractError("indices must be a non-empty 1D integer array")
        if idx_raw.dtype == np.bool_ or not np.issubdtype(idx_raw.dtype, np.integer):
            raise ContractError(f"indices must contain integers only (got dtype {idx_raw.dtype})")
        idx = idx_raw.astype(int)
        if np.any(idx < 0) or np.any(idx >= self.n_freq) or len(np.unique(idx)) != len(idx):
            raise ContractError(f"indices must be distinct integers in [0, {self.n_freq})")

        block = 2 * self.dim * self.dim
        coord_idx = np.concatenate([np.arange(k * block, (k + 1) * block) for k in idx])
        y_raw = object.__getattribute__(self, "y")
        cov_raw = object.__getattribute__(self, "cov")
        freqs_raw = object.__getattribute__(self, "freqs")
        new_y = y_raw[coord_idx]
        new_cov = cov_raw[np.ix_(coord_idx, coord_idx)]

        preserve_rat_chi2 = False
        if chi2 is not None:
            new_chi2 = float(chi2)
            new_conf: float | None = None
            new_cal = "explicit"
        elif self.confidence is not None:
            new_conf = self.confidence
            new_cal = self.calibration
            if new_cal == "hotelling" and self.n_bins is not None:
                new_chi2 = _hotelling_t2(len(new_y), self.n_bins, self.confidence)
            else:
                new_chi2 = _default_chi2(len(new_y), self.confidence)
        else:
            new_chi2 = self.chi2
            new_conf = None
            new_cal = self.calibration
            preserve_rat_chi2 = True

        new_rat: dict[str, Any] | None = None
        rs = self.rational_source
        if rs is not None:
            c_list = [int(i) for i in coord_idx]
            new_rat = {
                "dim": self.dim,
                "freq": [rs["freq"][int(k)] for k in idx],
                "y": [rs["y"][i] for i in c_list],
                "cov": [[rs["cov"][i][j] for j in c_list] for i in c_list],
                "chi2": rs["chi2"] if preserve_rat_chi2 else str(Fraction(repr(new_chi2))),
            }
            if "moments" in rs:
                new_rat["moments"] = [list(p) for p in rs["moments"]]

        return MatsubaraData(
            freqs=freqs_raw[idx],
            dim=self.dim,
            y=new_y,
            cov=new_cov,
            chi2=new_chi2,
            moments=self.moments,
            confidence=new_conf,
            covariance_mode=self.covariance_mode,
            calibration=new_cal,
            n_bins=self.n_bins,
            rational_source=new_rat,
        )

    def select_log_nodes(
        self,
        n_nodes: int,
        *,
        max_index: int | None = None,
        chi2: float | None = None,
    ) -> MatsubaraData:
        """Select up to ``n_nodes`` logarithmically spaced Matsubara indices."""
        if type(n_nodes) is not int or n_nodes < 1:
            raise ContractError(f"n_nodes must be a positive integer, got {n_nodes!r}")
        hi = self.n_freq - 1 if max_index is None else int(max_index)
        if hi < 0 or hi >= self.n_freq:
            raise ContractError(f"max_index must lie in [0, {self.n_freq - 1}], got {hi}")
        if n_nodes >= hi + 1:
            idx = np.arange(hi + 1, dtype=int)
        else:
            raw = np.round(np.geomspace(1.0, float(hi + 1), n_nodes)).astype(int) - 1
            idx = np.unique(np.clip(raw, 0, hi))
        return self.select_nodes(idx, chi2=chi2)

    def with_moments(self, moments: MomentBox | None) -> MatsubaraData:
        """Return a copy with the specified MomentBox attached (or None for pure Pick)."""
        new_rat: dict[str, Any] | None = None
        rs = self.rational_source
        if rs is not None:
            if moments is None:
                new_rat = {k: v for k, v in rs.items() if k != "moments"}
            elif moments.rational_intervals is not None:
                new_rat = dict(rs)
                new_rat["moments"] = [[a, b] for a, b in moments.rational_intervals]
        return MatsubaraData(
            freqs=object.__getattribute__(self, "freqs"),
            dim=self.dim,
            y=object.__getattribute__(self, "y"),
            cov=object.__getattribute__(self, "cov"),
            chi2=self.chi2,
            moments=moments,
            confidence=self.confidence,
            covariance_mode=self.covariance_mode,
            calibration=self.calibration,
            n_bins=self.n_bins,
            rational_source=new_rat,
        )

    def with_diagonal_covariance(self) -> MatsubaraData:
        """Return a copy dropping all off-diagonal covariance entries (for ablation studies)."""
        new_cal = self.calibration
        new_chi2 = self.chi2
        if self.calibration == "hotelling":
            new_cal = "chi2"
            if self.confidence is not None:
                new_chi2 = _default_chi2(self.dof, self.confidence)

        new_rat: dict[str, Any] | None = None
        rs = self.rational_source
        if rs is not None:
            n = len(rs["cov"])
            new_rat = dict(rs)
            new_rat["cov"] = [[rs["cov"][i][i] if i == j else "0" for j in range(n)] for i in range(n)]
            if new_chi2 != self.chi2:
                new_rat["chi2"] = str(Fraction(repr(new_chi2)))

        return MatsubaraData(
            freqs=object.__getattribute__(self, "freqs"),
            dim=self.dim,
            y=object.__getattribute__(self, "y"),
            cov=np.diag(np.diag(object.__getattribute__(self, "cov"))),
            chi2=new_chi2,
            moments=self.moments,
            confidence=self.confidence,
            covariance_mode="diagonal_ablation",
            calibration=new_cal,
            n_bins=self.n_bins,
            rational_source=new_rat,
        )

    def with_scaled_covariance(self, factor: float) -> MatsubaraData:
        """Return a copy with covariance multiplied by factor > 0 (e.g. 0.25 for half-std)."""
        if not (np.isfinite(factor) and factor > 0.0):
            raise ContractError(f"factor must be strictly positive, got {factor}")
        new_rat: dict[str, Any] | None = None
        rs = self.rational_source
        if rs is not None:
            qf = Fraction(repr(float(factor)))
            new_rat = dict(rs)
            new_rat["cov"] = [[str(Fraction(v) * qf) for v in row] for row in rs["cov"]]
        return MatsubaraData(
            freqs=object.__getattribute__(self, "freqs"),
            dim=self.dim,
            y=object.__getattribute__(self, "y"),
            cov=factor * object.__getattribute__(self, "cov"),
            chi2=self.chi2,
            moments=self.moments,
            confidence=self.confidence,
            covariance_mode=self.covariance_mode,
            calibration=self.calibration,
            n_bins=self.n_bins,
            rational_source=new_rat,
        )

    def per_frequency_marginal_distance(self, other_y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute marginal Mahalanobis shift sqrt(dg_k^T Sigma_{kk}^{-1} dg_k) per frequency."""
        y_raw = object.__getattribute__(self, "y")
        cov_raw = object.__getattribute__(self, "cov")
        delta = np.asarray(other_y, dtype=np.float64) - y_raw
        block = 2 * self.dim * self.dim
        out = np.empty(self.n_freq, dtype=np.float64)
        for k in range(self.n_freq):
            sl = slice(k * block, (k + 1) * block)
            dk = delta[sl]
            ck = cov_raw[sl, sl]
            cf = cho_factor(ck, lower=True, check_finite=False)
            val = float(dk @ cho_solve(cf, dk, check_finite=False))
            out[k] = float(np.sqrt(max(0.0, val)))
        return out


@dataclass(frozen=True)
class CausalAuditResult:
    """Immutable output of causality auditing and Mahalanobis-closest causal projection."""

    status: AuditStatus
    gamma_min: float
    gamma_lower: float | None
    gamma_upper: float | None
    projected_G: NDArray[np.complex128]
    projected_H: NDArray[np.complex128]
    projected_moments: tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]] | None
    whitened_residual: NDArray[np.float64]
    per_frequency_shift: NDArray[np.float64]
    pick_min_eigenvalue_observed: float
    pick_min_eigenvalue_projected: float
    witness_spectrum: DiscreteSpectrum | None
    solver_status: str
    solve_sec: float
    diagnostics: dict[str, Any]
    certificate: dict[str, Any] | None = None
    gamma_lower_str: str | None = None
    gamma_upper_str: str | None = None
    _diagnostics_json: str = field(default="{}", repr=False)
    _certificate_json: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "gamma_min", float(self.gamma_min))
        object.__setattr__(self, "projected_G", _freeze_array(object.__getattribute__(self, "projected_G")))
        object.__setattr__(self, "projected_H", _freeze_array(object.__getattribute__(self, "projected_H")))
        pm = object.__getattribute__(self, "projected_moments")
        if pm is not None:
            object.__setattr__(self, "projected_moments", tuple(_freeze_array(m) for m in pm))
        object.__setattr__(
            self, "whitened_residual", _freeze_array(object.__getattribute__(self, "whitened_residual"))
        )
        object.__setattr__(
            self,
            "per_frequency_shift",
            _freeze_array(object.__getattribute__(self, "per_frequency_shift")),
        )
        object.__setattr__(self, "pick_min_eigenvalue_observed", float(self.pick_min_eigenvalue_observed))
        object.__setattr__(self, "pick_min_eigenvalue_projected", float(self.pick_min_eigenvalue_projected))
        diag_raw = object.__getattribute__(self, "diagnostics")
        cert_raw = object.__getattribute__(self, "certificate")
        object.__setattr__(self, "_diagnostics_json", json.dumps(diag_raw))
        object.__setattr__(
            self,
            "_certificate_json",
            json.dumps(cert_raw, separators=(",", ":")) if cert_raw is not None else None,
        )
        object.__setattr__(self, "diagnostics", None)
        object.__setattr__(self, "certificate", None)

    def __getattribute__(self, name: str) -> Any:
        if name == "diagnostics":
            return json.loads(object.__getattribute__(self, "_diagnostics_json"))
        if name == "certificate":
            cj = object.__getattribute__(self, "_certificate_json")
            return json.loads(cj) if cj is not None else None
        val = object.__getattribute__(self, name)
        if name in ("projected_G", "projected_H", "whitened_residual", "per_frequency_shift") and isinstance(
            val, np.ndarray
        ):
            return _readonly_copy(val)
        if name == "projected_moments" and val is not None:
            return tuple(_readonly_copy(m) for m in val)
        return val

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary (for CLI and agent consumers)."""
        wr = object.__getattribute__(self, "whitened_residual")
        pfs = object.__getattribute__(self, "per_frequency_shift")
        return {
            "status": self.status,
            "gamma_min": self.gamma_min,
            "gamma_lower": self.gamma_lower,
            "gamma_upper": self.gamma_upper,
            "gamma_lower_exact": self.gamma_lower_str,
            "gamma_upper_exact": self.gamma_upper_str,
            "mahalanobis_distance": float(np.linalg.norm(wr)),
            "per_frequency_shift": [float(v) for v in pfs],
            "pick_min_eigenvalue_observed": self.pick_min_eigenvalue_observed,
            "pick_min_eigenvalue_projected": self.pick_min_eigenvalue_projected,
            "solver_status": self.solver_status,
            "solve_sec": self.solve_sec,
            "n_atoms": self.witness_spectrum.n_atoms if self.witness_spectrum is not None else 0,
            "max_atom_position": (
                self.witness_spectrum.max_abs_position if self.witness_spectrum is not None else None
            ),
            "has_certificate": object.__getattribute__(self, "_certificate_json") is not None,
            "diagnostics": self.diagnostics,
        }
