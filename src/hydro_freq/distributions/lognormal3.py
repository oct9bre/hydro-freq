"""Pure three-parameter Log-Normal distribution functions.

Parameter mapping: ``loc`` is the free threshold ``tau``, ``scale = exp(mu)``
where ``mu`` is the mean of ``log(X - tau)``, and ``shape = sigma`` is the
standard deviation of ``log(X - tau)``.  Matches
``scipy.stats.lognorm(s, loc=tau, scale=exp(mu))``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import lognorm

from .base import validate_parameters


def validate_shape(shape: float) -> float:
    """Validate the positive log-space standard deviation."""
    arr = np.asarray(shape, dtype=float)
    if arr.ndim != 0 or not np.isfinite(arr) or arr <= 0:
        raise ValueError("Log-Normal 3P shape (log-space sd) must be finite and > 0.")
    return float(arr)


def _validated(x: ArrayLike, loc: float, scale: float, shape: float) -> tuple[np.ndarray, bool]:
    loc, scale = validate_parameters(loc, scale)
    shape = validate_shape(shape)
    scalar_input = np.ndim(x) == 0
    arr = np.asarray(x, dtype=float)
    if arr.size == 0 or not np.all(arr > loc):
        raise ValueError("Log-Normal 3P requires values strictly above the threshold loc.")
    return arr, scalar_input


def rvs(
    shape: float,
    loc: float,
    scale: float,
    size: int,
    random_state: np.random.Generator,
) -> np.ndarray:
    """Draw three-parameter Log-Normal variates."""
    validate_parameters(loc, scale)
    validate_shape(shape)
    return lognorm.rvs(
        shape, loc=loc, scale=scale, size=size, random_state=random_state
    )


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Three-parameter Log-Normal CDF."""
    arr, scalar = _validated(x, loc, scale, shape)
    return float(lognorm.cdf(arr, shape, loc=loc, scale=scale)) if scalar else lognorm.cdf(arr, shape, loc=loc, scale=scale)


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Three-parameter Log-Normal survival function."""
    arr, scalar = _validated(x, loc, scale, shape)
    return float(lognorm.sf(arr, shape, loc=loc, scale=scale)) if scalar else lognorm.sf(arr, shape, loc=loc, scale=scale)


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Three-parameter Log-Normal quantile for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    shape = validate_shape(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = lognorm.ppf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 1.0
) -> float | np.ndarray:
    """Three-parameter Log-Normal inverse survival function for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    shape = validate_shape(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = lognorm.isf(q_arr, shape, loc=loc, scale=scale)
    return float(result) if scalar_input else result
