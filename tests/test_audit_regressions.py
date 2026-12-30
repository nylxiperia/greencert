"""Regression tests covering every blocker and important finding from the independent audit."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import cho_factor
from scipy.stats import chi2 as chi2_dist

from greencert import (
    ContractError,
    DiscreteSpectrum,
    MatsubaraData,
    MomentBox,
    SolverFailedError,
    VerificationError,
    audit_causality,
    certify_causality,
    project_causal,
    verify_certificate,
)
from greencert.cli import main as cli_main
from greencert.coords import build_pick_matrix, pack_greens_series


# --- B1: Numerical mode false verdicts ---
@pytest.mark.parametrize("n_freq", [15, 16, 17])
def test_b1_clean_two_atom_spectrum_never_falsified_in_numerical_mode(n_freq: int) -> None:
    s = (2 * np.arange(n_freq) + 1) * np.pi / 10.0
    G = -1j * s / (s * s + 0.64)
    data = MatsubaraData.from_greens(s, G, std=1e-3)
    res = audit_causality(data, certify=False)
    assert res.status != "falsified"


def test_b1_tiny_scale_noncausal_not_falsely_compatible() -> None:
    data = MatsubaraData.from_greens([1.0], [2e-15j], std=1e-15, chi2=1.0)
    res = audit_causality(data, certify=False)
    assert res.status == "falsified"
    assert res.gamma_min == pytest.approx(2.0, rel=1e-4)


# --- B2: Strict interior projection contract & CLI no silent downgrade ---
@pytest.mark.parametrize("n_freq", [10, 14, 16])
def test_b2_strict_interior_cholesky_and_bounded_displacement(n_freq: int) -> None:
    s = (2 * np.arange(n_freq) + 1) * np.pi / 10.0
    G = -1j * s / (s * s + 0.64)
    data = MatsubaraData.from_greens(s, G, std=1e-3)
    try:
        G_proj = project_causal(data, strict_interior=True)
    except SolverFailedError:
        return  # Acceptable explicit refusal when strict interior realization is ill-conditioned
    P = build_pick_matrix(s, pack_greens_series(G_proj), dim=1)
    cho_factor(P, lower=True)
    # Must not silently replace clean data with 300-sigma reference anchor!
    shifts = data.per_frequency_marginal_distance(pack_greens_series(G_proj))
    assert float(np.max(shifts)) < 1.0


def test_b2_cli_project_strict_interior_never_silently_downgrades(tmp_path: Path) -> None:
    s = (2 * np.arange(16) + 1) * np.pi / 10.0
    G = -1j * s / (s * s + 0.64)
    data = MatsubaraData.from_greens(s, G, std=1e-3)
    inst = {
        "dim": 1,
        "freq": [str(Fraction(repr(float(v)))) for v in data.freqs],
        "y": [str(Fraction(repr(float(v)))) for v in data.y],
        "cov": [[str(Fraction(repr(float(data.cov[i, j])))) for j in range(data.dof)] for i in range(data.dof)],
        "chi2": str(Fraction(repr(float(data.chi2)))),
    }
    p = tmp_path / "n16.json"
    p.write_text(json.dumps(inst), encoding="utf-8")
    try:
        rc = cli_main(["project", str(p), "--strict-interior", "--out", str(tmp_path / "out.json")])
        assert rc == 0
        out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        G_out = np.array(out["projected_G_real"]) + 1j * np.array(out["projected_G_imag"])
        cho_factor(build_pick_matrix(s, pack_greens_series(G_out), dim=1), lower=True)
    except SolverFailedError:
        pass  # Explicit failure is valid; silent downgrade is forbidden


# --- B3: Immutability & deep copy of rational source / certificates ---
def test_b3_mutating_caller_dict_or_arrays_cannot_desync_certificate() -> None:
    instance = {
        "dim": 1,
        "freq": [1],
        "y": [-2, 0],
        "cov": [[1, 0], [0, 1]],
        "chi2": 1,
        "extra_metadata": 0.5,  # Must be stripped from canonical rational_source!
    }
    data = MatsubaraData.from_json(instance)
    instance["y"][0] = 0  # Caller mutates dict after loading!

    with pytest.raises(ValueError):
        data.y[0] = 0.0  # Stored arrays must be read-only!

    cert = certify_causality(data)
    assert cert.status == "falsified"
    assert cert.gamma_lower >= 1.999999
    assert "extra_metadata" not in cert.to_dict()["instance"]

    d = cert.to_dict()
    d["ticks"][0] = 0
    assert cert.ticks[0] > 10**9  # Mutating to_dict() must not affect cert


# --- B4: select_nodes preserves explicit chi2 and exact rational_source ---
def test_b4_select_nodes_preserves_explicit_chi2_and_exact_rationals() -> None:
    data = MatsubaraData.from_greens([1.0], [2j], std=1.0, chi2=1.0)
    sub1 = data.select_nodes([0])
    sub2 = data.select_log_nodes(1)
    assert sub1.chi2 == 1.0
    assert sub2.chi2 == 1.0
    assert audit_causality(sub1).status == "falsified"

    rat = MatsubaraData.from_json(
        {
            "dim": 1,
            "freq": ["1/3", "2/3"],
            "y": ["1/2", "0", "1/4", "0"],
            "cov": [
                ["1", "0", "0", "0"],
                ["0", "1", "0", "0"],
                ["0", "0", "1", "0"],
                ["0", "0", "0", "1"],
            ],
            "chi2": "5/2",
        }
    )
    sub_rat = rat.select_nodes([0])
    rs = sub_rat.get_rational_source()
    assert rs is not None
    assert rs["freq"] == ["1/3"]
    assert rs["chi2"] == "5/2"


# --- B5: Upstream MIT license & provenance notice ---
def test_b5_upstream_ana_cont_license_and_provenance_present() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "examples" / "data"
    lic = (data_dir / "LICENSE").read_text(encoding="utf-8")
    prov = (data_dir / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "Josef Kaufmann" in lic
    assert "MIT License" in lic
    assert "ab5aa80ce834cfbf7d4eeba4e5df97b89482e276" in prov


# --- I1: Certified result fields never contradict verified interval ---
def test_i1_certified_result_consistent_even_under_max_iter_zero() -> None:
    data = MatsubaraData.from_greens([1.0], [2j], std=1.0, chi2=1.0)
    res = audit_causality(data, certify=True, max_iter=0)
    assert res.status == "falsified"
    assert res.gamma_lower is not None and res.gamma_upper is not None
    assert res.gamma_lower <= res.gamma_min <= res.gamma_upper
    assert res.pick_min_eigenvalue_projected >= -1e-12


# --- I2: Outward rounding of float bounds ---
def test_i2_outward_float_rounding() -> None:
    data = MatsubaraData.from_greens([1.0], [1j], std=1e-7, chi2=1.0)
    cert = certify_causality(data)
    assert Fraction(cert.gamma_lower) <= cert.gamma_lower_exact
    assert Fraction(cert.gamma_upper) >= cert.gamma_upper_exact


# --- I3: Malformed JSON containers strictly rejected with VerificationError ---
def test_i3_malformed_containers_rejected() -> None:
    data = MatsubaraData.from_greens([1.0], [-1j], std=1.0, chi2=1.0)
    base = certify_causality(data).to_dict()

    for mutator in [
        lambda c: c["instance"].__setitem__("freq", "1"),
        lambda c: c["instance"].__setitem__("cov", ["10", "01"]),
        lambda c: c.__setitem__("atoms", ["00"]),
        lambda c: c.__setitem__("atoms", [{"0": 1, "1": 2}]),
        lambda c: c.__setitem__("schema", "bogus"),
        lambda c: c["instance"].pop("chi2"),
        lambda c: c.pop("dual"),
    ]:
        bad = copy.deepcopy(base)
        mutator(bad)
        with pytest.raises(VerificationError):
            verify_certificate(bad)


# --- I4: Hotelling T^2 finite-sample calibration ---
def test_i4_from_samples_uses_hotelling_t2_by_default() -> None:
    rng = np.random.default_rng(123)
    freqs = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    G = -1j * freqs / (freqs**2 + 1.0)
    samples = G[None, :] + 1e-2 * (rng.normal(size=(30, 3)) + 1j * rng.normal(size=(30, 3)))
    data = MatsubaraData.from_samples(freqs, samples, covariance="full", confidence=0.99)
    assert data.calibration == "hotelling"
    assert data.chi2 > float(chi2_dist.ppf(0.99, df=data.dof))


# --- I5: Singular-center moment box with positive width ---
def test_i5_singular_center_moment_box_succeeds() -> None:
    data = MatsubaraData.from_greens([1.0], [-1j], std=1e-2, chi2=1.0)
    mbox = MomentBox.from_matrices(1.0, 0.0, 0.0, half_width=1e-3)
    res = audit_causality(data.with_moments(mbox), certify=True)
    assert res.status == "compatible"


# --- I6: Strict input validation ---
def test_i6_strict_input_validation() -> None:
    with pytest.raises(ContractError, match="not symmetric"):
        MatsubaraData.from_canonical([1.0], [1.0, 0.0], [[1e-12, 1e-12], [0.0, 1e-12]], dim=1)
    with pytest.raises(ContractError, match="must be a scalar"):
        MatsubaraData.from_greens([1.0, 2.0], np.zeros((2, 2, 2)), std=[[1.0], [2.0]])
    d = MatsubaraData.from_greens([1.0, 2.0], [-1j, -0.5j], std=1e-2)
    with pytest.raises(ContractError, match="integers only"):
        d.select_nodes([1.7])
    with pytest.raises(ContractError, match="finite"):
        DiscreteSpectrum(positions=np.array([np.inf]), weights=np.array([[[1.0]]]))
    with pytest.raises(ContractError, match="positive semidefinite"):
        DiscreteSpectrum(positions=np.array([0.0]), weights=np.array([[[-1.0]]]))


# --- I9: True -O-safe pure stdlib isolation (both verify_cert and top-level verify_certificate) ---
def test_i9_true_stdlib_isolation_under_optimize() -> None:
    code = (
        "import sys; "
        "from greencert import verify_certificate, verify_certificate_file; "
        "import greencert.verify_cert; "
        "banned = [m for m in ('numpy', 'scipy', 'clarabel') if m in sys.modules]; "
        "sys.exit(1 if banned else 0)"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --- Round-2 adversarial regressions ---
def test_r2_1_clean_n16_small_std_never_falsified() -> None:
    s = (2 * np.arange(16) + 1) * np.pi / 10.0
    G = -1j * s / (s * s + 0.64)
    data = MatsubaraData.from_greens(s, G, std=1e-5)
    res = audit_causality(data, certify=False)
    assert res.status != "falsified"


@pytest.mark.parametrize(
    ("G_val", "std_val"),
    [
        (1.0 + 2e-15j, 1e-15),
        (1e12 + 0.002j, 1e-3),
    ],
)
def test_r2_1_mixed_scale_noncausal_never_compatible(G_val: complex, std_val: float) -> None:
    data = MatsubaraData.from_greens([1.0], [G_val], std=std_val, chi2=1.0)
    res = audit_causality(data, certify=False)
    assert res.status == "falsified"
    assert res.gamma_min == pytest.approx(2.0, rel=1e-4)


def test_r2_2_strict_projection_baseline_and_cli_verdict(tmp_path: Path) -> None:
    s = (2 * np.arange(15) + 1) * np.pi / 10.0
    G = -1j * s / (s * s + 0.64)
    data = MatsubaraData.from_greens(s, G, std=1e-3)
    try:
        G_proj = project_causal(data, strict_interior=True)
        shifts = data.per_frequency_marginal_distance(pack_greens_series(G_proj))
        assert float(np.max(shifts)) < 1.0
    except SolverFailedError:
        pass

    # Compatible mixed-scale case must never be labeled falsified by CLI project
    inst = {
        "dim": 1,
        "freq": ["1"],
        "y": ["-999/1000", "1000000"],
        "cov": [["1", "0"], ["0", "1"]],
        "chi2": "1",
    }
    p = tmp_path / "mixed.json"
    p.write_text(json.dumps(inst), encoding="utf-8")
    out_p = tmp_path / "mixed_out.json"
    assert cli_main(["project", str(p), "--strict-interior", "--out", str(out_p)]) == 0
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    assert payload["status"] == "compatible"
    assert "projection_gamma" in payload


def test_r2_3_full_immutability_and_replace_invalidation() -> None:
    d = MatsubaraData.from_json(
        {"dim": 1, "freq": [1], "y": [-2, 0], "cov": [[1, 0], [0, 1]], "chi2": 1}
    )
    rs = d.rational_source
    assert rs is not None
    rs["chi2"] = "100"
    assert d.rational_source is not None and d.rational_source["chi2"] == "1"

    # Flipping write flag on returned view must not mutate internal state
    y_view = d.y
    y_view.setflags(write=True)
    y_view[0] = 999.0
    assert d.y[0] == -2.0

    # Changing chi2 via fresh construction must invalidate stale rational snapshot
    d2 = MatsubaraData(
        freqs=d.freqs,
        dim=d.dim,
        y=d.y,
        cov=d.cov,
        chi2=100.0,
        _rational_json=d._rational_json,
    )
    assert d2.rational_source is None
    assert certify_causality(d2).status == "compatible"

    cert = certify_causality(d)
    p = cert.payload
    p["ticks"][0] = 0
    assert cert.ticks[0] > 10**9


def test_r2_4_certified_strict_containment_and_extreme_scale_witness() -> None:
    d1 = MatsubaraData.from_greens([1.0], [1.0 + 1.000000001e-9j], std=1e-9, chi2=1.0)
    r1 = audit_causality(d1, certify=True)
    assert r1.status == "falsified"
    assert r1.gamma_lower is not None and r1.gamma_upper is not None
    assert r1.gamma_lower <= r1.gamma_min <= r1.gamma_upper

    d2 = MatsubaraData.from_greens([1.0], [2e-42j], std=1e-42, chi2=1.0)
    r2 = audit_causality(d2, certify=True, max_iter=0)
    assert r2.status == "falsified"
    assert r2.gamma_lower is not None and r2.gamma_upper is not None
    assert r2.gamma_lower <= r2.gamma_min <= r2.gamma_upper


def test_r2_5_diagonal_conversion_recomputes_chi2_consistently() -> None:
    rng = np.random.default_rng(120)
    freqs = np.array([0.5, 1.5], dtype=np.float64)
    samples = 2j + rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    full = MatsubaraData.from_samples(freqs, samples, covariance="full", confidence=0.95)
    diag1 = full.with_diagonal_covariance()
    diag2 = diag1.select_nodes([0, 1])
    assert diag1.calibration == "chi2"
    assert diag1.chi2 == pytest.approx(diag2.chi2, rel=1e-12)


def test_r2_6_full_box_hankel_anchor_search() -> None:
    box = MomentBox.from_matrices(1.0, 1.1, 1.0, half_width=(0.01, 0.3, 0.01))
    data = MatsubaraData.from_greens([1.0], [-0.45 - 0.5j], std=1e-2, chi2=1.0, moments=box)
    res = audit_causality(data, certify=True)
    assert res.status == "compatible"
    assert res.gamma_upper is not None and res.gamma_upper < 1e-4


def test_r2_7_strict_validation_and_null_schema_rejection(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="positive semidefinite"):
        DiscreteSpectrum([0.0], [[[-1e-15]]])
    with pytest.raises(ContractError, match="real-valued"):
        DiscreteSpectrum(np.array([1j]), [[[1.0]]])
    d = MatsubaraData.from_greens([1.0, 2.0], [-1j, -0.5j], std=1e-2)
    with pytest.raises(ContractError, match="booleans"):
        d.select_nodes([False, 1])

    # Explicit null schema/ticks and huge int JSON -> VerificationError
    cert = certify_causality(MatsubaraData.from_greens([1.0], [-1j], std=1.0, chi2=1.0)).to_dict()
    for field_name in ("schema", "ticks"):
        bad = copy.deepcopy(cert)
        bad[field_name] = None
        with pytest.raises(VerificationError):
            verify_certificate(bad)

    huge_file = tmp_path / "huge.json"
    huge_file.write_text('{"dim": ' + "9" * 5000 + "}", encoding="utf-8")
    from greencert import verify_certificate_file

    with pytest.raises(VerificationError):
        verify_certificate_file(huge_file)


# --- Round-3 adversarial regressions ---
def test_r3_b1_heterogeneous_uncertainties_never_falsely_compatible() -> None:
    d = MatsubaraData.from_greens([1.0, 3.0], [2e-12j, 0j], std=[1e-12, 1.0], chi2=1.0)
    try:
        r = audit_causality(d, certify=False)
        assert r.status != "compatible"
        if r.status == "falsified":
            assert r.gamma_min == pytest.approx(2.0, rel=1e-3)
    except SolverFailedError:
        pass  # Refusing an infeasible float64 projection is sound; false compatible is forbidden


def test_r3_b2_exact_float_snapshot_equality_and_moment_rational_validation() -> None:
    d = MatsubaraData.from_json(
        {
            "dim": 1,
            "freq": [1],
            "y": ["-2e-151", 0],
            "cov": [["1e-302", 0], [0, "1e-302"]],
            "chi2": 1,
        }
    )
    changed = MatsubaraData(
        [1.0],
        1,
        d.y,
        9e-302 * np.eye(2),
        1.0,
        rational_source=d.rational_source,
    )
    assert changed.rational_source is None
    cert = certify_causality(changed)
    assert cert.status == "compatible"
    assert cert.gamma_upper < 0.7

    # Inconsistent rational_intervals on MomentBox must raise ContractError
    with pytest.raises(ContractError, match="rational_intervals"):
        MomentBox(
            dim=1,
            low=np.array([0.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            rational_intervals=(("0", "2"), ("0", "1"), ("0", "1")),
        )


def test_r3_i1_dataclasses_replace_works_and_invalidates_stale_snapshot() -> None:
    import dataclasses

    d = MatsubaraData.from_json(
        {"dim": 1, "freq": [1], "y": [-2, 0], "cov": [[1, 0], [0, 1]], "chi2": 1}
    )
    d_chi = dataclasses.replace(d, chi2=100.0)
    assert d_chi.rational_source is None
    assert certify_causality(d_chi).status == "compatible"

    d_y = dataclasses.replace(d, y=np.array([2.0, 0.0]))
    assert d_y.rational_source is None
    assert certify_causality(d_y).status == "compatible"

    d_cov = dataclasses.replace(d, cov=100.0 * np.eye(2))
    assert d_cov.rational_source is None
    assert certify_causality(d_cov).status == "compatible"

    mbox = MomentBox.from_matrices(1.0, 0.0, 1.0, half_width=0.1)
    d_mom = dataclasses.replace(d, moments=mbox)
    assert d_mom.rational_source is None


def test_r3_i2_negative_decision_margin_and_numpy_bool_rejected() -> None:
    d = MatsubaraData.from_greens([1.0], [0.99j], std=1.0, chi2=1.0)
    with pytest.raises(ContractError, match="decision_margin"):
        audit_causality(d, decision_margin=-0.1)
    with pytest.raises(ContractError, match="decision_margin"):
        audit_causality(d, decision_margin=float("nan"))

    d2 = MatsubaraData.from_greens([1.0, 2.0], [-1j, -0.5j], std=1e-2)
    with pytest.raises(ContractError, match="booleans"):
        d2.select_nodes([np.bool_(False), 1])


# --- Round-4 adversarial regressions ---
def test_r4_b1_all_four_heterogeneous_cases_never_falsely_compatible() -> None:
    cases: list[MatsubaraData] = []

    # 1. Three-node scalar violation (U1 <= 3 U3, exact lb = 7 / sqrt(10) ~ 2.2136)
    cases.append(
        MatsubaraData.from_greens(
            [1.0, 3.0, 5.0],
            [-1e-11j, -1e-12j, 0.0j],
            std_real=1.0,
            std_imag=[1e-12, 1e-12, 1.0],
            chi2=1.0,
        )
    )

    # 2. Two-orbital diagonal violation
    G_diag = np.zeros((2, 2, 2), dtype=np.complex128)
    G_diag[0, 0, 0] = 2e-12j
    std_diag = np.ones((2, 2, 2), dtype=np.float64)
    std_diag[0, 0, 0] = 1e-12
    cases.append(MatsubaraData.from_greens([1.0, 3.0], G_diag, std=std_diag, chi2=1.0))

    # 3. Two-orbital off-diagonal violation (U_00 = U_11 = 1e-12, U_01 = 4e-12 -> indefinite!)
    G_off = np.zeros((2, 2, 2), dtype=np.complex128)
    G_off[0] = np.array([[-1e-12j, -4e-12j], [-4e-12j, -1e-12j]], dtype=np.complex128)
    std_off = np.ones((2, 2, 2), dtype=np.float64)
    std_off[0] = 1e-12
    cases.append(MatsubaraData.from_greens([1.0, 3.0], G_off, std=std_off, chi2=1.0))

    # 4. Heterogeneous moment box (tight freq 0 violates M0 upper bound)
    mbox = MomentBox.from_matrices(1.0, 0.0, 1.0, half_width=(1e-12, 1.0, 1.0))
    cases.append(
        MatsubaraData.from_greens(
            [1.0, 3.0],
            [-1.0j - 3.5e-12j, -0.3j],
            std=[1e-12, 1.0],
            chi2=1.0,
            moments=mbox,
        )
    )

    for d in cases:
        try:
            res = audit_causality(d, certify=False)
            assert res.status != "compatible"
        except SolverFailedError:
            pass
        try:
            project_causal(d, strict_interior=False)
            # If projection succeeds, it must not claim compatible
            assert audit_causality(d, certify=False).status != "compatible"
        except SolverFailedError:
            pass


def test_r4_i1_exact_rational_moment_replacement_and_empty_interval() -> None:
    import dataclasses

    d = MatsubaraData.from_json(
        {
            "dim": 1,
            "freq": ["1"],
            "y": ["1/2", "0"],
            "cov": [["1/100", "0"], ["0", "1/100"]],
            "chi2": "1",
            "moments": [["1/2", "1"], ["-1", "1"], ["0", "2"]],
        }
    )
    new_box = MomentBox.from_canonical_intervals(
        [["1/2", "0.99999999999999999"], ["-1", "1"], ["0", "2"]],
        dim=1,
    )
    d_rep = dataclasses.replace(d, moments=new_box)
    # Old snapshot had upper bound "1"; must be invalidated even though both round to float 1.0!
    assert d_rep.rational_source is None
    cert = certify_causality(d_rep).to_dict()
    assert cert["instance"]["moments"][0][1] == str(Fraction("0.99999999999999999"))

    # Mathematically empty rational interval that rounds to identical floats must be rejected
    with pytest.raises(ContractError, match="Empty rational moment interval"):
        MomentBox(
            dim=1,
            low=np.array([1.0, -1.0, 0.0]),
            high=np.array([1.0, 1.0, 2.0]),
            rational_intervals=(("1.00000000000000001", "1"), ("-1", "1"), ("0", "2")),
        )


# --- Round-5 adversarial regressions ---
def test_r5_b1_sub_ulp_indefinite_heterogeneous_never_compatible() -> None:
    U = np.array([[0.5, 1.2], [1.2, 2.8799999999999994]], dtype=np.float64)
    d = MatsubaraData.from_greens([1.0], -1j * U[None], std_real=1.0, std_imag=1e-17, chi2=1.0)
    try:
        r = audit_causality(d, certify=False)
        assert r.status != "compatible"
    except SolverFailedError:
        pass
    with pytest.raises(SolverFailedError):
        project_causal(d)


def test_r5_b2_large_V_cannot_cancel_small_U_in_pick_matrix() -> None:
    d = MatsubaraData.from_canonical(
        [1.0],
        [1.0, 1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1e17],
        np.eye(8),
        dim=2,
        chi2=1.0,
    )
    r = audit_causality(d, certify=False)
    assert r.status == "falsified"
    assert r.gamma_min > 2.4


def test_r5_b3_returned_projection_is_validated_witness_and_cli_gated(tmp_path: Path) -> None:
    d = MatsubaraData.from_greens(
        [1.0],
        [-3.5j],
        std=1.0,
        chi2=1.0,
        moments=MomentBox.from_matrices(1.0, 0.0, 1.0, half_width=(0.0, 1.0, 1.0)),
    )
    G_proj = project_causal(d)
    assert float(-G_proj[0].imag) <= 1.0

    # Default CLI project must enforce the same feasibility gate as Python project_causal()
    inst = {
        "dim": 1,
        "freq": ["1", "3", "5"],
        "y": ["1/100000000000", "0", "1/1000000000000", "0", "0", "0"],
        "cov": [
            ["1/1000000000000000000000000" if i == j and i in (0, 2) else ("1" if i == j else "0") for j in range(6)]
            for i in range(6)
        ],
        "chi2": "1",
    }
    p = tmp_path / "het3.json"
    p.write_text(json.dumps(inst), encoding="utf-8")
    with pytest.raises(SolverFailedError):
        cli_main(["project", str(p), "--out", str(tmp_path / "het3_out.json")])


def test_r5_i1_reverse_rational_to_float_moment_replacement_invalidates_snapshot() -> None:
    import dataclasses

    d = MatsubaraData.from_json(
        {
            "dim": 1,
            "freq": ["1"],
            "y": ["1/2", "0"],
            "cov": [["1/100", "0"], ["0", "1/100"]],
            "chi2": "1",
            "moments": [["1/2", "0.99999999999999999"], ["-1", "1"], ["0", "2"]],
        }
    )
    float_box = MomentBox(dim=1, low=np.array([0.5, -1.0, 0.0]), high=np.array([1.0, 1.0, 2.0]))
    d_rep = dataclasses.replace(d, moments=float_box)
    assert d_rep.rational_source is None
    cert = certify_causality(d_rep).to_dict()
    assert cert["instance"]["moments"][0][1] == "1"




