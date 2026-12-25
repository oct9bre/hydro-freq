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


def _cdf_sf(
    x: ArrayLike,
    loc: float,
    scale: float,
    shape: float,
    *,
    survival: bool,
) -> float | np.ndarray:
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(x) == 0
    arr = np.asarray(x, dtype=float)
    positive = arr > 0.0
    safe = np.where(positive, arr, 1.0)
    function = pearson3.sf if survival else pearson3.cdf
    result = np.asarray(
        function(np.log10(safe), gamma, loc=loc, scale=scale), dtype=float
    )
    result = np.where(positive, result, 0.0 if not survival else 1.0)
    result = np.where(np.isnan(arr), np.nan, result)
    return float(result) if scalar_input else result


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
    """Log-Pearson III CDF (0 at non-positive values, the support boundary)."""
    return _cdf_sf(x, loc, scale, shape, survival=False)


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Log-Pearson III survival function (1 at non-positive values)."""
    return _cdf_sf(x, loc, scale, shape, survival=True)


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
