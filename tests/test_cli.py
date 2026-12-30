"""End-to-end tests for the greencert CLI."""

from __future__ import annotations

import json
from pathlib import Path

from greencert.cli import main


def _write_sample_instance(path: Path) -> Path:
    inst = {
        "dim": 1,
        "freq": ["1/2", "3/2", "5/2"],
        "y": ["2/5", "0", "6/13", "0", "10/29", "0"],
        "cov": [
            ["1/10000" if i == j else "0" for j in range(6)]
            for i in range(6)
        ],
        "chi2": "16812/1000",
    }
    path.write_text(json.dumps(inst), encoding="utf-8")
    return path


def test_cli_audit_project_certify_verify(tmp_path: Path, capsys) -> None:
    inst_path = _write_sample_instance(tmp_path / "inst.json")
    cert_path = tmp_path / "cert.json"
    proj_path = tmp_path / "proj.json"

    assert main(["audit", str(inst_path), "--certify", "--out-cert", str(cert_path)]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["status"] == "compatible"
    assert audit_out["has_certificate"] is True
    assert cert_path.exists()

    assert main(["verify-cert", str(cert_path)]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["verified"] is True

    assert main(["project", str(inst_path), "--strict-interior", "--out", str(proj_path)]) == 0
    proj_out = json.loads(proj_path.read_text(encoding="utf-8"))
    assert len(proj_out["projected_G_real"]) == 3

    assert main(["benchmark", "--freqs", "4", "--dims", "1", "2"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert len(bench_out) == 2

    import pytest

    with pytest.raises(SystemExit):
        main(["audit", str(inst_path), "--out-cert", str(tmp_path / "unused.json")])
