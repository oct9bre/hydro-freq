"""Pure Gamma distribution functions with a fixed-zero threshold.

Parameter mapping: ``shape = a > 0``, ``scale = theta > 0``, ``loc = 0``.
Matches ``scipy.stats.gamma(a, loc=0, scale=theta)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import gamma as scipy_gamma

from .base import validate_parameters


def validate_gamma_parameters(
    loc: float, scale: float, shape: float
) -> tuple[float, float, float]:
    """Validate the fixed-zero threshold, positive scale and positive shape."""
    loc, scale = validate_parameters(loc, scale)
    if loc != 0.0:
        raise ValueError("Gamma threshold loc must be 0 in this implementation.")
    shape_arr = np.asarray(shape, dtype=float)
    if shape_arr.ndim != 0 or not np.isfinite(shape_arr) or shape_arr <= 0:
        raise ValueError("Gamma shape must be finite and > 0.")
    return loc, scale, float(shape_arr)


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Gamma CDF."""
    loc, scale, shape = validate_gamma_parameters(loc, scale, shape)
    scalar_input = np.ndim(x) == 0
    result = scipy_gamma.cdf(np.asarray(x, dtype=float), shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Gamma survival function."""
    loc, scale, shape = validate_gamma_parameters(loc, scale, shape)
    scalar_input = np.ndim(x) == 0
    result = scipy_gamma.sf(np.asarray(x, dtype=float), shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Gamma quantile for ``0 < q < 1``."""
    loc, scale, shape = validate_gamma_parameters(loc, scale, shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = scipy_gamma.ppf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Gamma inverse survival function for ``0 < q < 1``."""
    loc, scale, shape = validate_gamma_parameters(loc, scale, shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = scipy_gamma.isf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result
