"""Pure Log-Pearson III distribution functions (base-10 convention).

``Y = log10(X)`` follows Pearson III with parameters ``loc = mu_log``,
``scale = sigma_log`` and ``shape = gamma``.  Quantiles are transformed back
with ``X = 10**Y``.  Only strictly positive observations are accepted.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import pearson3

from .base import validate_parameters
from .pearson3 import validate_skew

LOG_BASE = 10.0


def _positive(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0 or not np.all(arr > 0):
        raise ValueError("Log-Pearson III requires strictly positive values.")
    return arr


def rvs(
    shape: float,
    loc: float,
    scale: float,
    size: int,
    random_state: np.random.Generator,
) -> np.ndarray:
    """Draw log-Pearson III variates (base 10)."""
    return LOG_BASE ** pearson3.rvs(
        shape, loc=loc, scale=scale, size=size, random_state=random_state
    )


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Log-Pearson III CDF."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(x) == 0
    result = pearson3.cdf(np.log10(_positive(x)), gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Log-Pearson III survival function."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(x) == 0
    result = pearson3.sf(np.log10(_positive(x)), gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Log-Pearson III quantile for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = LOG_BASE ** pearson3.ppf(q_arr, gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Log-Pearson III inverse survival function for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = LOG_BASE ** pearson3.isf(q_arr, gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result
