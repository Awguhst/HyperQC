"""Exception and warning types."""
from __future__ import annotations


class HyperQCError(RuntimeError):
    """Base class for HyperQC errors."""


class HyperQCMemoryError(HyperQCError, MemoryError):
    """A request exceeds the configured RAM / VRAM / disk budget and no
    lower memory tier may be used."""


class PrecisionViolation(HyperQCError):
    """A reduced-precision result failed its error bound and could not be
    repaired at higher precision."""


class HyperQCFallbackWarning(UserWarning):
    """A method or operation is running on a slower / different backend than
    requested (e.g. stock PySCF instead of an accelerated path)."""


class HyperQCPrecisionWarning(UserWarning):
    """A reduced-precision path was abandoned (or is being used on request)."""


class HyperQCPerformanceWarning(UserWarning):
    """The environment is configured in a way that is known to be slow."""
