"""Pure Normal distribution functions, with the common fit signature.

``shape`` is accepted but unused so that all distribution modules share one
calling convention.  No fitting or file I/O happens here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .base import validate_parameters


def _argument(value: ArrayLike, scalar_input: bool, result: np.ndarray):
    return float(result) if scalar_input else result


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Normal CDF ``P(X <= x)``."""
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(x) == 0
    return _argument(x, scalar_input, norm.cdf(np.asarray(x, dtype=float), loc, scale))


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Normal survival function."""
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(x) == 0
    return _argument(x, scalar_input, norm.sf(np.asarray(x, dtype=float), loc, scale))


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Normal quantile for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    return _argument(q, scalar_input, norm.ppf(q_arr, loc, scale))


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """Normal inverse survival function for ``0 < q < 1``."""
    loc, scale = validate_parameters(loc, scale)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if q_arr.size == 0 or not np.all((q_arr > 0.0) & (q_arr < 1.0)):
        raise ValueError("q must satisfy 0 < q < 1.")
    return _argument(q, scalar_input, norm.isf(q_arr, loc, scale))
