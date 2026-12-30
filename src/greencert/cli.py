"""JSON-emitting CLI for greencert (designed for both physicists and AI agents)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cholesky

from .api import audit_causality, certify_causality, project_causal, verify_certificate_file
from .coords import pack_greens_series
from .domain import MatsubaraData, MomentBox


def _load_data(path: Path, *, drop_moments: bool = False, diagonal: bool = False) -> MatsubaraData:
    data = MatsubaraData.from_json(path)
    if drop_moments:
        data = data.with_moments(None)
    if diagonal:
        data = data.with_diagonal_covariance()
    return data


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.out_cert and not args.certify:
        raise SystemExit("Error: --out-cert requires --certify")
    data = _load_data(args.input, drop_moments=args.no_moments, diagonal=args.diagonal)
    res = audit_causality(data, certify=args.certify, realize_spectrum=not args.no_spectrum)
    out = res.to_dict()
    if args.out_cert and res.certificate is not None:
        args.out_cert.write_text(json.dumps(res.certificate, separators=(",", ":")), encoding="utf-8")
        out["certificate_path"] = str(args.out_cert)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_project(args: argparse.Namespace) -> int:
    data = _load_data(args.input, drop_moments=args.no_moments, diagonal=args.diagonal)
    audit = audit_causality(data, certify=False, realize_spectrum=False)
    G_raw = project_causal(data, strict_interior=args.strict_interior)
    G_out = G_raw[:, None, None] if data.dim == 1 else G_raw
    y_out = pack_greens_series(G_out)
    L = cholesky(data.cov, lower=True, check_finite=False)
    z_out = np.linalg.solve(L, y_out - data.y)
    proj_gamma = float(np.linalg.norm(z_out)) / data.chi
    shifts = data.per_frequency_marginal_distance(y_out)

    payload: dict[str, Any] = {
        "status": audit.status,
        "strict_interior": bool(args.strict_interior),
        "gamma_min": audit.gamma_min,
        "projection_gamma": proj_gamma,
        "dim": data.dim,
        "freq": [float(s) for s in data.freqs],
        "projected_G_real": G_out.real.tolist(),
        "projected_G_imag": G_out.imag.tolist(),
        "per_frequency_shift": [float(v) for v in shifts],
    }
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_certify(args: argparse.Namespace) -> int:
    data = _load_data(args.input, drop_moments=args.no_moments, diagonal=args.diagonal)
    cert = certify_causality(data)
    if args.out:
        cert.save(args.out)
    summary = dict(cert.verified)
    if args.out:
        summary["certificate_path"] = str(args.out)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_cert(args: argparse.Namespace) -> int:
    if args.instance:
        res = verify_certificate_file(args.certificate, args.instance)
    else:
        res = verify_certificate_file(args.certificate)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    for n_freq in args.freqs:
        for dim in args.dims:
            idx = (
                np.unique(
                    np.round(np.geomspace(1.0, max(float(n_freq * 5), 20.0), n_freq)).astype(int)
                )
                - 1
            )
            while len(idx) < n_freq:
                idx = np.append(idx, int(idx[-1]) + 1)
            freqs = (2 * idx + 1) * np.pi / 10.0
            poles = np.linspace(-2.0, 2.0, 64)
            G = np.zeros((n_freq, dim, dim), dtype=np.complex128)
            m0 = np.zeros((dim, dim), dtype=np.complex128)
            m1 = np.zeros((dim, dim), dtype=np.complex128)
            m2 = np.zeros((dim, dim), dtype=np.complex128)
            for p in poles:
                A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
                W = (A @ A.conj().T) / (64.0 * dim)
                for k, s in enumerate(freqs):
                    G[k] += W / (1j * s - p)
                m0 += W
                m1 += p * W
                m2 += (p * p) * W
            noise = 1e-3 * (rng.normal(size=G.shape) + 1j * rng.normal(size=G.shape))
            moments = (
                MomentBox.from_matrices(m0, m1, m2, half_width=(1e-3, 5e-3, 1e-2))
                if args.moments
                else None
            )
            data = MatsubaraData.from_greens(freqs, G + noise, std=1e-3, moments=moments)
            t0 = time.perf_counter()
            res = audit_causality(data, certify=False, realize_spectrum=False)
            dt = time.perf_counter() - t0
            rows.append(
                {
                    "n_freq": n_freq,
                    "dim": dim,
                    "dof": data.dof,
                    "psd_dim": res.diagnostics["psd_dim"],
                    "has_moments": args.moments,
                    "solve_sec": round(dt, 4),
                    "gamma_min": round(res.gamma_min, 6),
                    "status": res.status,
                }
            )
    print(json.dumps(rows, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="greencert",
        description="Certified causality auditing and causal projection for Matsubara Green's functions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit causality and compute minimum error inflation gamma_min.")
    p_audit.add_argument("input", type=Path, help="Input JSON instance file.")
    p_audit.add_argument("--certify", action="store_true", help="Emit and verify zero-float rational certificate.")
    p_audit.add_argument("--out-cert", type=Path, default=None, help="Path to write verified certificate JSON (requires --certify).")
    p_audit.add_argument("--no-moments", action="store_true", help="Ignore moment box (pure Pick test).")
    p_audit.add_argument("--diagonal", action="store_true", help="Drop off-diagonal covariance entries.")
    p_audit.add_argument("--no-spectrum", action="store_true", help="Skip finite-atom witness extraction.")
    p_audit.set_defaults(func=_cmd_audit)

    p_proj = sub.add_parser("project", help="Compute Mahalanobis-closest causal Matsubara Green's function.")
    p_proj.add_argument("input", type=Path, help="Input JSON instance file.")
    p_proj.add_argument("--out", type=Path, default=None, help="Output JSON path (stdout if omitted).")
    p_proj.add_argument("--strict-interior", action="store_true", help="Return Cholesky-verified strictly PD finite-atom realization.")
    p_proj.add_argument("--no-moments", action="store_true", help="Ignore moment box.")
    p_proj.add_argument("--diagonal", action="store_true", help="Drop off-diagonal covariance entries.")
    p_proj.set_defaults(func=_cmd_project)

    p_cert = sub.add_parser("certify", help="Generate and verify a self-contained zero-float certificate.")
    p_cert.add_argument("input", type=Path, help="Input JSON instance file.")
    p_cert.add_argument("--out", type=Path, default=None, help="Path to save self-contained certificate JSON.")
    p_cert.add_argument("--no-moments", action="store_true", help="Ignore moment box.")
    p_cert.add_argument("--diagonal", action="store_true", help="Drop off-diagonal covariance entries.")
    p_cert.set_defaults(func=_cmd_certify)

    p_ver = sub.add_parser("verify-cert", help="Independently verify a rational certificate (zero-float).")
    p_ver.add_argument("certificate", type=Path, help="Certificate JSON path.")
    p_ver.add_argument("--instance", type=Path, default=None, help="Optional separate instance JSON path.")
    p_ver.set_defaults(func=_cmd_verify_cert)

    p_bench = sub.add_parser("benchmark", help="Measure native Clarabel solve times across (N, d) sizes.")
    p_bench.add_argument("--freqs", nargs="+", type=int, default=[6, 12, 18], help="Frequency counts N.")
    p_bench.add_argument("--dims", nargs="+", type=int, default=[1, 2, 3], help="Orbital dimensions d.")
    p_bench.add_argument("--moments", action="store_true", help="Include M0, M1, M2 moment boxes.")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
