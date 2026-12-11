"""Hydro-Freq: extreme-value flood-frequency analysis for annual maximum series.

Version 1 is Gumbel (EV1); later versions add further families.  Parameters are
named ``loc`` and ``scale`` (``scipy.stats.gumbel_r`` conventions); HYFRAN may
label the same quantities ``u`` and ``alpha``.

The three public data helpers are loaded on first access.  Keeping package
import cheap lets ``hydro-freq explain`` answer without importing NumPy,
Pandas or SciPy.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_ATTRIBUTES = {
    "AMSData": ("hydro_freq.data", "AMSData"),
    "load_ams_csv": ("hydro_freq.data", "load_ams_csv"),
    "validate_ams": ("hydro_freq.data", "validate_ams"),
}

__all__ = ["AMSData", "load_ams_csv", "validate_ams"]


def __getattr__(name: str) -> Any:
    """Load a public data helper (or the ``data`` module) on first access."""
    if name == "data":
        value: Any = import_module("hydro_freq.data")
        globals()[name] = value
        return value
    target = _LAZY_ATTRIBUTES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazy public names in ``dir(hydro_freq)``."""
    return sorted(set(globals()) | set(_LAZY_ATTRIBUTES) | {"data"})
