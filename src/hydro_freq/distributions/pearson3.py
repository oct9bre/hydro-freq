"""Pure Pearson type III distribution functions.

Parameter mapping: ``shape = gamma`` (the population skewness, matching
``scipy.stats.pearson3``), ``loc = mu`` (the mean) and ``scale = sigma``
(the standard deviation).  ``gamma = 0`` is the Normal limit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import pearson3

from .base import validate_parameters


def validate_skew(shape: float) -> float:
    """Validate the finite Pearson III skewness parameter."""
    arr = np.asarray(shape, dtype=float)
    if arr.ndim != 0 or not np.isfinite(arr):
        raise ValueError("shape (skewness) must be a finite scalar.")
    return float(arr)


def rvs(
    shape: float,
    loc: float,
    scale: float,
    size: int,
    random_state: np.random.Generator,
) -> np.ndarray:
    """Draw Pearson III variates (used by the bootstrap simulator)."""
    return pearson3.rvs(
        shape, loc=loc, scale=scale, size=size, random_state=random_state
    )


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Pearson III CDF."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(x) == 0
    result = pearson3.cdf(np.asarray(x, dtype=float), gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Pearson III survival function."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(x) == 0
    result = pearson3.sf(np.asarray(x, dtype=float), gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Pearson III quantile for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = pearson3.ppf(q_arr, gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Pearson III inverse survival function for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    gamma = validate_skew(shape)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    result = pearson3.isf(q_arr, gamma, loc=loc, scale=scale)
    return float(result) if scalar_input else result
