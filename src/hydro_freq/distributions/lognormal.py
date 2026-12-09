"""Pure Log-Normal distribution functions.

Parameter mapping: ``loc`` is fixed at 0 (the threshold), ``scale = exp(mu)``
where ``mu`` is the mean of ``log(x)``, and ``shape = s`` is the standard
deviation of ``log(x)``.  This matches ``scipy.stats.lognorm(s, loc=0, scale)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import lognorm

from .base import validate_parameters


def validate_lognormal_parameters(
    loc: float, scale: float, shape: float
) -> tuple[float, float, float]:
    """Validate the fixed-zero threshold, positive scale and positive shape."""
    loc, scale = validate_parameters(loc, scale)
    if loc != 0.0:
        raise ValueError("Log-Normal threshold loc must be 0 in this implementation.")
    shape_arr = np.asarray(shape, dtype=float)
    if (
        shape_arr.ndim != 0
        or not np.isfinite(shape_arr)
        or shape_arr <= 0
    ):
        raise ValueError("Log-Normal shape (log-space sd) must be finite and > 0.")
    return loc, scale, float(shape_arr)


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Log-Normal CDF."""
    loc, scale, shape = validate_lognormal_parameters(loc, scale, shape)
    scalar_input = np.ndim(x) == 0
    result = lognorm.cdf(np.asarray(x, dtype=float), shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Log-Normal survival function."""
    loc, scale, shape = validate_lognormal_parameters(loc, scale, shape)
    scalar_input = np.ndim(x) == 0
    result = lognorm.sf(np.asarray(x, dtype=float), shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Log-Normal quantile for ``0 < q < 1``."""
    loc, scale, shape = validate_lognormal_parameters(loc, scale, shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = lognorm.ppf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Log-Normal inverse survival function for ``0 < q < 1``."""
    loc, scale, shape = validate_lognormal_parameters(loc, scale, shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = lognorm.isf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result
