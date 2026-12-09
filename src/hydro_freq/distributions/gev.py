"""Pure generalised extreme value (GEV) distribution functions, maximum form.

``F(x) = exp(-(1 + xi * (x - loc) / scale) ** (-1 / xi))`` for ``xi != 0``,
with the ``xi = 0`` limit equal to the Gumbel distribution.  The zero-shape
formulas are shared with :mod:`hydro_freq.distributions.gumbel` through
:mod:`hydro_freq.distributions.base`.

Important convention: SciPy's ``scipy.stats.genextreme`` uses shape ``c = -xi``.
At ``c = 0`` it is the same distribution as ``gumbel_r`` with the same
``loc`` and ``scale``.  All cross-checks convert the sign explicitly.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .base import (
    as_output,
    gumbel_cdf,
    gumbel_isf,
    gumbel_ppf,
    gumbel_sf,
    validate_parameters,
    validate_probabilities,
)

ZERO_TOLERANCE = 1e-14


def validate_shape(shape: float) -> float:
    """Validate the finite GEV shape parameter ``xi``."""
    arr = np.asarray(shape, dtype=float)
    if arr.ndim != 0 or not np.isfinite(arr):
        raise ValueError("shape (xi) must be a finite scalar.")
    return float(arr)


def _scaled(x: ArrayLike, loc: float, scale: float) -> tuple[np.ndarray, bool]:
    scalar_input = np.ndim(x) == 0
    return np.asarray(x, dtype=float), scalar_input


def cdf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """GEV CDF at ``x`` with parameters ``loc``, ``scale`` and ``shape`` (xi)."""
    loc, scale = validate_parameters(loc, scale)
    xi = validate_shape(shape)
    if abs(xi) < ZERO_TOLERANCE:
        return gumbel_cdf(x, loc, scale)
    x_arr, scalar_input = _scaled(x, loc, scale)
    t = 1.0 + xi * (x_arr - loc) / scale
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        core = t ** (-1.0 / xi)
        result = np.exp(-core)
    # t <= 0 lies outside the distribution's support.
    result = np.where(t <= 0, 0.0 if xi > 0 else 1.0, result)
    return as_output(result, scalar_input)


def sf(
    x: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """GEV survival function ``P(X > x)`` (stable in the upper tail)."""
    loc, scale = validate_parameters(loc, scale)
    xi = validate_shape(shape)
    if abs(xi) < ZERO_TOLERANCE:
        return gumbel_sf(x, loc, scale)
    x_arr, scalar_input = _scaled(x, loc, scale)
    t = 1.0 + xi * (x_arr - loc) / scale
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        core = t ** (-1.0 / xi)
        result = -np.expm1(-core)
    result = np.where(t <= 0, 1.0 if xi > 0 else 0.0, result)
    return as_output(result, scalar_input)


def ppf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """GEV quantile for ``0 < q < 1``: ``loc + scale * ((-ln q)**(-xi) - 1) / xi``."""
    loc, scale = validate_parameters(loc, scale)
    xi = validate_shape(shape)
    if abs(xi) < ZERO_TOLERANCE:
        return gumbel_ppf(q, loc, scale)
    q_arr, scalar_input = validate_probabilities(q)
    y = -np.log(q_arr)
    reduced = np.exp(-xi * np.log(y))
    result = loc + scale * (reduced - 1.0) / xi
    return as_output(result, scalar_input)


def isf(
    q: ArrayLike, loc: float = 0.0, scale: float = 1.0, shape: float = 0.0
) -> float | np.ndarray:
    """GEV inverse survival function, equivalent to ``ppf(1 - q)``."""
    loc, scale = validate_parameters(loc, scale)
    xi = validate_shape(shape)
    if abs(xi) < ZERO_TOLERANCE:
        return gumbel_isf(q, loc, scale)
    q_arr, scalar_input = validate_probabilities(q)
    y = -np.log1p(-q_arr)
    reduced = np.exp(-xi * np.log(y))
    result = loc + scale * (reduced - 1.0) / xi
    return as_output(result, scalar_input)
