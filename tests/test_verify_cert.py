"""Tests for pure-stdlib zero-float verification, adversarial tampering, and paper archive parity."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from greencert import (
    MatsubaraData,
    VerificationError,
    certify_causality,
    verify_certificate,
    verify_certificate_file,
)


def test_verify_cert_module_is_pure_stdlib() -> None:
    """Running greencert.verify_cert in a fresh interpreter must NOT import numpy/scipy/clarabel."""
    code = (
        "import sys, greencert.verify_cert; "
        "banned = [m for m in ('numpy', 'scipy', 'clarabel') if m in sys.modules]; "
        "sys.exit(f'Unexpected third-party imports: {banned}' if banned else 0)"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_standalone_cli_verification_under_optimize(tmp_path: Path) -> None:
    freqs = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    G = -1j * freqs / (freqs**2 + 1.0)
    G[1] -= 0.05j  # causal violation
    data = MatsubaraData.from_greens(freqs, G, std=1e-3)
    cert = certify_causality(data)
    assert cert.status == "falsified"

    cert_file = cert.save(tmp_path / "cert.json")
    proc = subprocess.run(
        [sys.executable, "-O", "-m", "greencert.verify_cert", str(cert_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["verified"] is True
    assert parsed["status"] == "falsified"
    assert parsed["ticks"] == list(cert.ticks)


def test_adversarial_tampering_rejected(tmp_path: Path) -> None:
    freqs = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    G = -1j * freqs / (freqs**2 + 1.0)
    data = MatsubaraData.from_greens(freqs, G, std=2e-3)
    cert = certify_causality(data).to_dict()

    # 1. Tampered ticks
    bad_ticks = copy.deepcopy(cert)
    bad_ticks["ticks"][1] += 1
    with pytest.raises(VerificationError, match="tick mismatch"):
        verify_certificate(bad_ticks)

    # 2. Negative scalar atom weight
    bad_atom = copy.deepcopy(cert)
    bad_atom["atoms"][0][1] = "-1/100"
    with pytest.raises(VerificationError, match="negative scalar atom"):
        verify_certificate(bad_atom)

    # 3. Boolean masquerading as int in dual
    bad_bool = copy.deepcopy(cert)
    bad_bool["dual"][0][0] = True
    with pytest.raises(VerificationError, match="integer required"):
        verify_certificate(bad_bool)

    # 4. Float literal in strict JSON file
    float_file = tmp_path / "float_cert.json"
    bad_float = copy.deepcopy(cert)
    bad_float["instance"]["chi2"] = 1.5
    float_file.write_text(json.dumps(bad_float), encoding="utf-8")
    with pytest.raises(VerificationError, match="non-rational JSON literal"):
        verify_certificate_file(float_file)

    # 5. Duplicate JSON key
    dup_file = tmp_path / "dup.json"
    dup_file.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(VerificationError, match="duplicate JSON key"):
        verify_certificate_file(dup_file)


def test_paper_archive_example3_parity() -> None:
    """Verify exact bit-for-bit parity on the bundled 3-orbital rational archive fixture."""
    fixture_dir = Path(__file__).resolve().parent / "fixtures"
    inst_path = fixture_dir / "example3.json"
    cert_path = fixture_dir / "example3_cert.json"

    # 1. Verify original archived two-file certificate directly
    ver = verify_certificate_file(cert_path, inst_path)
    assert ver["verified"] is True
    assert ver["ticks"] == [240765758, 240765797]
    assert ver["status"] == "compatible"

    # 2. Independently re-solve & certify with greencert's native Clarabel engine
    data = MatsubaraData.from_json(inst_path)
    new_cert = certify_causality(data)
    assert new_cert.status == "compatible"
    assert new_cert.gamma_lower <= 0.24076580
    assert new_cert.gamma_upper >= 0.24076575
    assert (new_cert.gamma_upper - new_cert.gamma_lower) < 1e-4
