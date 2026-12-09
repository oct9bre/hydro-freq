"""Validation and Gumbel core formulas shared by the distribution modules.

``loc`` and ``scale`` have the same meaning and validity rules for Gumbel and
GEV, and quantile probabilities share the same domain.  At ``xi = 0`` GEV is
exactly Gumbel, so the Gumbel closed forms live here too; both distribution
modules import them from this single source of truth instead of importing one
another.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def validate_parameters(loc: float, scale: float) -> tuple[float, float]:
    """Validate scalar ``loc`` and finite positive ``scale``."""
    loc_arr = np.asarray(loc, dtype=float)
    if loc_arr.ndim != 0 or not np.isfinite(loc_arr):
        raise ValueError("loc must be a finite scalar.")
    scale_arr = np.asarray(scale, dtype=float)
    if scale_arr.ndim != 0 or not np.isfinite(scale_arr) or scale_arr <= 0:
        raise ValueError("scale must be a finite scalar strictly greater than 0.")
    return float(loc_arr), float(scale_arr)


def validate_probabilities(q: ArrayLike) -> tuple[np.ndarray, bool]:
    """Return probabilities as an array, rejecting values outside (0, 1)."""
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0:
        raise ValueError("q must contain at least one probability.")
    if not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1 (endpoints are not accepted).")
    return q_arr, scalar_input


def as_output(values: np.ndarray, scalar_input: bool) -> float | np.ndarray:
    """Return a Python float for scalar input, preserving array shape otherwise."""
    return float(values) if scalar_input else values


def gumbel_cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0
) -> float | np.ndarray:
    """Gumbel cumulative distribution function ``P(X <= x)``."""
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(x) == 0
    x_arr = np.asarray(x, dtype=float)
    z = (x_arr - loc) / scale
    with np.errstate(over="ignore"):
        result = np.exp(-np.exp(-z))
    return as_output(result, scalar_input)


def gumbel_sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0
) -> float | np.ndarray:
    """Gumbel survival function ``P(X > x)``.

    Uses ``-expm1(-exp(-z))`` rather than ``1 - cdf`` to retain accuracy in
    the upper tail.
    """
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(x) == 0
    x_arr = np.asarray(x, dtype=float)
    z = (x_arr - loc) / scale
    with np.errstate(over="ignore"):
        result = -np.expm1(-np.exp(-z))
    return as_output(result, scalar_input)


def gumbel_ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0
) -> float | np.ndarray:
    """Gumbel quantile (inverse CDF) for ``0 < q < 1``.

    ``x(q) = loc - scale * ln(-ln(q))``.
    """
    loc, scale = validate_parameters(loc, scale)
    q_arr, scalar_input = validate_probabilities(q)
    result = loc - scale * np.log(-np.log(q_arr))
    return as_output(result, scalar_input)


def gumbel_isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0
) -> float | np.ndarray:
    """Gumbel inverse survival function for ``0 < q < 1``.

    Equivalent to ``ppf(1 - q)``; uses ``log1p`` for accuracy near ``q = 1``.
    """
    loc, scale = validate_parameters(loc, scale)
    q_arr, scalar_input = validate_probabilities(q)
    result = loc - scale * np.log(-np.log1p(-q_arr))
    return as_output(result, scalar_input)
