"""Standalone zero-float rational verifier for greencert certificates.

Uses ONLY Python's standard library (fractions, json, math, pathlib, argparse).
Safe under ``python -O`` (all checks raise explicit VerificationError, never ``assert``).
Zero imports of numpy, scipy, or clarabel.

CLI usage:
    python -O -m greencert.verify_cert cert.json
    python -O -m greencert.verify_cert instance.json cert.json
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
from typing import Any

from .exceptions import VerificationError

GRID = 10**9
SUPPORTED_SCHEMAS = frozenset({"greencert.v1"})


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise VerificationError(msg)


def _require_list(x: Any, name: str) -> list[Any]:
    _need(type(x) is list, f"{name} must be a JSON array (list), got {type(x).__name__}")
    return x


def _integer(x: Any) -> int:
    _need(type(x) is int, f"integer required, got {type(x).__name__}")
    return int(x)


def _readq(x: Any) -> Q:
    _need(
        type(x) in (str, int),
        f"explicit rational string or int required, got {type(x).__name__}",
    )
    try:
        return Q(x)
    except (ValueError, ZeroDivisionError) as exc:
        raise VerificationError(f"invalid rational value {x!r}") from exc


def _distinct_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in items:
        _need(k not in out, f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_float(token: str) -> Any:
    raise VerificationError(f"non-rational JSON literal {token!r}")


def load_strict_json(path: str | Path) -> dict[str, Any]:
    """Load JSON rejecting floats, NaN/Infinity, and duplicate keys."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        obj = json.loads(
            text,
            parse_float=_reject_float,
            parse_constant=_reject_float,
            object_pairs_hook=_distinct_pairs,
        )
    except VerificationError:
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise VerificationError(f"failed to read strict JSON {path}: {exc}") from exc
    _need(type(obj) is dict, "JSON root must be an object")
    return obj


def _pairs(d: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(d) for j in range(i + 1, d)]


def _dot(a: list[Q], b: list[Q]) -> Q:
    _need(len(a) == len(b), "vector dimension mismatch")
    total = Q(0)
    for x, y in zip(a, b, strict=True):
        if x and y:
            total += x * y
    return total


def _ldl(A: list[list[Q]], *, strict: bool = True) -> tuple[list[list[Q]], list[Q]]:
    """Exact rational LDL^T decomposition with positive (or nonnegative Schur) pivot check."""
    n = len(A)
    _need(n > 0, "empty matrix")
    for i in range(n):
        _need(len(A[i]) == n, "matrix is not square")
        for j in range(i):
            _need(A[i][j] == A[j][i], "matrix is not symmetric")
    L = [[Q(1) if i == j else Q(0) for j in range(n)] for i in range(n)]
    diag: list[Q] = []
    for i in range(n):
        col = [u * w for u, w in zip(L[i][:i], diag, strict=True)]
        pivot = A[i][i] - _dot(L[i][:i], col)
        _need(pivot > 0 or (not strict and pivot == 0), "nonpositive pivot in LDL^T")
        diag.append(pivot)
        for j in range(i + 1, n):
            rem = A[j][i] - _dot(L[j][:i], col)
            if pivot:
                L[j][i] = rem / pivot
            else:
                _need(rem == 0, "zero pivot with nonzero off-diagonal column")
    return L, diag


def _check_psd_atom(w: list[Q], dim: int) -> None:
    """Verify exact positive semidefiniteness of a Hermitian d x d atom weight."""
    _need(len(w) == dim * dim, "wrong atom weight length")
    if dim == 1:
        _need(w[0] >= 0, "negative scalar atom weight")
        return
    if dim == 2:
        a, b, c, e = w
        _need(a >= 0 and b >= 0 and a * b >= c * c + e * e, "indefinite 2x2 atom weight")
        return
    # General d: lossless realification [[Re A, -Im A], [Im A, Re A]] rational Schur complement
    A = [[Q(0)] * (2 * dim) for _ in range(2 * dim)]
    for i in range(dim):
        A[i][i] = A[i + dim][i + dim] = w[i]
    for idx, (i, j) in enumerate(_pairs(dim)):
        u, v = w[dim + 2 * idx], w[dim + 2 * idx + 1]
        A[i][j] = A[j][i] = A[i + dim][j + dim] = A[j + dim][i + dim] = u
        A[i + dim][j] = A[j][i + dim] = v
        A[i][j + dim] = A[j + dim][i] = -v
    _ldl(A, strict=False)


def _evaluate_atoms(atoms: list[list[Q]], freq: list[Q], dim: int) -> list[Q]:
    """Evaluate exact H(s) = (U_s, V_s) and moments (M0, M1, M2) from rational atoms."""
    h = dim * dim
    y = [Q(0)] * (h * (2 * len(freq) + 3))
    _need(len(atoms) > 0, "empty spectrum")
    for row in atoms:
        _need(len(row) == 1 + h, "wrong atom row length")
        x = row[0]
        weights = row[1:]
        _check_psd_atom(weights, dim)
        factors: list[Q] = []
        for s in freq:
            den = s * s + x * x
            _need(den > 0, "zero denominator")
            factors.append(s / den)
            factors.append(-x / den)
        factors.extend([Q(1), x, x * x])
        for k, t in enumerate(factors):
            if t == 0:
                continue
            base = h * k
            for j, w in enumerate(weights):
                if w:
                    y[base + j] += t * w
    return y


def _distance2(res: list[Q], L: list[list[Q]], diag: list[Q] | None = None) -> Q:
    """Exact quadratic form res^T (L diag L^T)^{-1} res via forward substitution."""
    n = len(L)
    _need(len(res) == n, "residual dimension mismatch")
    z: list[Q] = []
    for i, (r, row) in enumerate(zip(res, L, strict=True)):
        _need(
            len(row) == n and row[i] > 0 and not any(row[i + 1 :]),
            "invalid lower triangular factor",
        )
        z.append((r - _dot(row[:i], z)) / row[i])
    if diag is None:
        return _dot(z, z)
    total = Q(0)
    for x, t in zip(z, diag, strict=True):
        _need(t > 0, "nonpositive LDL diagonal")
        if x:
            total += x * x / t
    return total


def _dual_coefficients(
    cols: list[Any],
    has_mom: bool,
    freq: list[Q],
    dim: int,
) -> tuple[list[Q], list[Q]]:
    """Extract exact rational (c, d) in tr(Z Z^H P(g, m)) = c^T g + d^T m."""
    n = len(freq)
    size = dim * (n + (2 if has_mom else 0))
    h = dim * dim
    _require_list(cols, "dual")
    _need(len(cols) > 0, "missing dual columns")
    int_cols: list[list[int]] = []
    for col in cols:
        c_list = _require_list(col, "dual column")
        _need(len(c_list) == 2 * size, f"wrong dual column size: expected {2 * size}, got {len(c_list)}")
        int_cols.append([_integer(e) for e in c_list])

    def entry(i: int, j: int) -> tuple[int, int]:
        re_val = 0
        im_val = 0
        for v in int_cols:
            re_val += v[i] * v[j] + v[i + size] * v[j + size]
            im_val += v[i + size] * v[j] - v[i] * v[j + size]
        return re_val, im_val

    cd = [Q(0)] * (2 * h * n + 3 * h * (1 if has_mom else 0))
    p_list = _pairs(dim)

    def add(i: int, j: int, pos: int, real_coeff: Q | int, imag_coeff: Q | int = 0) -> None:
        coeff: list[tuple[int, int]] = [entry(dim * i + k, dim * j + k) for k in range(dim)]
        for k, m in p_list:
            u = entry(dim * i + k, dim * j + m)
            w = entry(dim * i + m, dim * j + k)
            coeff.append((u[0] + w[0], u[1] + w[1]))
            coeff.append((u[1] - w[1], w[0] - u[0]))
        for k, (a_val, t_val) in enumerate(coeff):
            if a_val and real_coeff:
                cd[pos + k] += a_val * real_coeff
            if t_val and imag_coeff:
                cd[pos + k] += t_val * imag_coeff

    for i, s in enumerate(freq):
        for j, t in enumerate(freq):
            w_st = Q(2, 1) / (s + t)
            add(i, j, 2 * h * i, w_st)
            add(i, j, 2 * h * i + h, 0, w_st)
        if has_mom:
            add(i, n, 2 * h * i, 2)
            add(i, n, 2 * h * i + h, 0, 2)
            add(i, n + 1, 2 * h * i, 0, 2 * s)
            add(i, n + 1, 2 * h * i + h, -2 * s)
            add(i, n + 1, 2 * h * n, 0, -2)
    if has_mom:
        add(n, n, 2 * h * n, 1)
        add(n, n + 1, 2 * h * n + h, 2)
        add(n + 1, n + 1, 2 * h * n + 2 * h, 1)

    return cd[: 2 * h * n], cd[2 * h * n :]


def format_ticks(k: int) -> str:
    """Format a 10^-9 grid integer tick as a 9-decimal string."""
    return f"{k // GRID}.{k % GRID:09d}"


def _parse_instance(
    obj: dict[str, Any],
) -> tuple[list[Q], list[list[Q]], list[Q], bool, list[Q], list[Q], list[Q], Q, int]:
    _need(type(obj) is dict, "instance must be a JSON object")
    for req in ("dim", "freq", "y", "cov", "chi2"):
        _need(req in obj, f"missing required instance field {req!r}")

    dim = _integer(obj["dim"])
    _need(dim >= 1, "dim must be >= 1")
    freq_raw = _require_list(obj["freq"], "freq")
    freq = [_readq(v) for v in freq_raw]
    _need(
        len(freq) > 0 and all(s > 0 for s in freq) and len(set(freq)) == len(freq),
        "invalid frequency nodes",
    )
    y_raw = _require_list(obj["y"], "y")
    y = [_readq(v) for v in y_raw]
    n = 2 * dim * dim * len(freq)
    cov_raw = _require_list(obj["cov"], "cov")
    _need(len(cov_raw) == n and len(y) == n, "data/covariance dimension mismatch")
    cov = [[_readq(v) for v in _require_list(row, "cov row")] for row in cov_raw]
    L, diag = _ldl(cov, strict=True)
    chi2 = _readq(obj["chi2"])
    _need(chi2 > 0, "chi2 must be strictly positive")

    has_mom = "moments" in obj and obj["moments"] is not None
    center: list[Q] = []
    width: list[Q] = []
    if has_mom:
        box = _require_list(obj["moments"], "moments")
        _need(len(box) == 3 * dim * dim, "moment box dimension mismatch")
        for pair in box:
            p_list = _require_list(pair, "moment interval")
            _need(len(p_list) == 2, "moment interval must be [low, high]")
            lo, hi = _readq(p_list[0]), _readq(p_list[1])
            _need(lo <= hi, "empty moment interval (low > high)")
            center.append((lo + hi) / 2)
            width.append((hi - lo) / 2)
    else:
        center = [Q(0)] * (3 * dim * dim)
        width = [Q(0)] * (3 * dim * dim)
    return y, L, diag, has_mom, freq, center, width, chi2, dim


def verify_certificate_dict(
    certificate: dict[str, Any],
    instance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independently verify a greencert rational certificate using exact arithmetic only."""
    _need(type(certificate) is dict, "certificate must be a JSON object")
    if "schema" in certificate:
        _need(
            isinstance(certificate["schema"], str) and certificate["schema"] in SUPPORTED_SCHEMAS,
            f"unsupported certificate schema {certificate['schema']!r}",
        )

    inst = instance if instance is not None else certificate.get("instance")
    _need(type(inst) is dict, "missing instance payload")
    assert type(inst) is dict

    y, L, diag, has_mom, freq, center, width, chi2, dim = _parse_instance(inst)
    n = len(y)

    _need("dual" in certificate, "missing dual witness")
    _need("atoms" in certificate, "missing primal atoms witness")
    dual_raw = _require_list(certificate["dual"], "dual")
    atoms_raw = _require_list(certificate["atoms"], "atoms")

    c, d = _dual_coefficients(dual_raw, has_mom, freq, dim)
    b = _dot(c, y)
    if has_mom:
        b += _dot(d, center) + _dot([abs(v) for v in d], width)

    a_vec = [_dot(c, list(col)) for col in zip(*L, strict=True)]
    denom = chi2 * sum((x * x * t for x, t in zip(a_vec, diag, strict=True) if x), Q(0))
    _need(denom > 0, "zero dual support direction")
    lower_sq = (min(Q(0), b) ** 2) / denom

    atoms_q = [[_readq(v) for v in _require_list(row, "atom row")] for row in atoms_raw]
    pred = _evaluate_atoms(atoms_q, freq, dim)
    if has_mom:
        for val, ctr, hw in zip(pred[n:], center, width, strict=True):
            _need(abs(val - ctr) <= hw, "primal witness spectrum violates moment box")
    upper_sq = _distance2([p - t for p, t in zip(pred[:n], y, strict=True)], L, diag) / chi2
    _need(lower_sq <= upper_sq, "broken sandwich: lower^2 > upper^2")

    lo_tick = isqrt(lower_sq.numerator * (GRID**2) // lower_sq.denominator)
    hi_tick = isqrt(upper_sq.numerator * (GRID**2) // upper_sq.denominator)
    if hi_tick * hi_tick * upper_sq.denominator < upper_sq.numerator * (GRID**2):
        hi_tick += 1

    if "ticks" in certificate:
        raw_ticks = _require_list(certificate["ticks"], "ticks")
        _need(len(raw_ticks) == 2, "ticks must be [lo, hi]")
        expected = [_integer(raw_ticks[0]), _integer(raw_ticks[1])]
        _need(
            [lo_tick, hi_tick] == expected,
            f"tick mismatch: verified {[lo_tick, hi_tick]} != stored {expected}",
        )

    if lo_tick > GRID:
        status = "falsified"
    elif hi_tick <= GRID:
        status = "compatible"
    else:
        status = "indeterminate"

    return {
        "verified": True,
        "status": status,
        "ticks": [lo_tick, hi_tick],
        "gamma_lower": format_ticks(lo_tick),
        "gamma_upper": format_ticks(hi_tick),
        "width": format_ticks(hi_tick - lo_tick),
        "dim": dim,
        "n_freq": len(freq),
        "has_moments": has_mom,
        "n_atoms": len(atoms_q),
        "n_dual_cols": len(dual_raw),
    }


def verify_certificate_file(
    cert_path: str | Path,
    instance_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load strict rational JSON file(s) and independently verify the certificate."""
    if instance_path is not None:
        inst = load_strict_json(instance_path)
        cert = load_strict_json(cert_path)
        return verify_certificate_dict(cert, inst)
    cert = load_strict_json(cert_path)
    return verify_certificate_dict(cert)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m greencert.verify_cert",
        description="Pure-stdlib zero-float rational verifier for greencert certificates.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        type=Path,
        help="Either [cert.json] or [instance.json, cert.json]",
    )
    args = parser.parse_args(argv)
    if len(args.files) == 1:
        res = verify_certificate_file(args.files[0])
    elif len(args.files) == 2:
        res = verify_certificate_file(args.files[1], args.files[0])
    else:
        parser.error("Expected 1 file (self-contained cert.json) or 2 files (instance.json cert.json)")
        return 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
