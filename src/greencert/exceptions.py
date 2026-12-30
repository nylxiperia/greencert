"""Custom exception hierarchy for greencert."""

from __future__ import annotations


class GreenCertError(Exception):
    """Base exception for all greencert errors."""


class ContractError(GreenCertError, ValueError):
    """Raised when input arguments violate mathematical or schema preconditions."""


class SolverFailedError(GreenCertError, RuntimeError):
    """Raised when the conic SDP solver or spectrum extraction fails to produce a valid result."""


class VerificationError(GreenCertError, ValueError):
    """Raised when an exact rational certificate fails independent zero-float verification."""
