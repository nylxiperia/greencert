"""greencert: Certified causality auditing and causal projection for Matsubara Green's functions.

Uses lazy attribute resolution so ``python -O -m greencert.verify_cert`` and
``from greencert import verify_certificate, verify_certificate_file`` run with
Python's standard library alone (zero numpy/scipy/clarabel imports).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .exceptions import (
    ContractError,
    GreenCertError,
    SolverFailedError,
    VerificationError,
)

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MatsubaraData": ("greencert.domain", "MatsubaraData"),
    "MomentBox": ("greencert.domain", "MomentBox"),
    "DiscreteSpectrum": ("greencert.domain", "DiscreteSpectrum"),
    "CausalAuditResult": ("greencert.domain", "CausalAuditResult"),
    "RationalCertificate": ("greencert.api", "RationalCertificate"),
    "audit_causality": ("greencert.api", "audit_causality"),
    "project_causal": ("greencert.api", "project_causal"),
    "certify_causality": ("greencert.api", "certify_causality"),
    "verify_certificate": ("greencert.verify_cert", "verify_certificate_dict"),
    "verify_certificate_file": ("greencert.verify_cert", "verify_certificate_file"),
    "plot_causality_audit": ("greencert.plot", "plot_causality_audit"),
}

__all__ = [
    "__version__",
    "MatsubaraData",
    "MomentBox",
    "DiscreteSpectrum",
    "CausalAuditResult",
    "RationalCertificate",
    "audit_causality",
    "project_causal",
    "certify_causality",
    "verify_certificate",
    "verify_certificate_file",
    "plot_causality_audit",
    "GreenCertError",
    "ContractError",
    "SolverFailedError",
    "VerificationError",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'greencert' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
