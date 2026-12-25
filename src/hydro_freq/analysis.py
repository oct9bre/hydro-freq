"""Return-period tables and fitted probabilities for an AMS.

The return-period relationship is ``T = 1 / (1 - q)``, hence ``q = 1 - 1/T``
for ``T > 1``.  The reduced variate is ``y = -ln(-ln(q))`` for Gumbel and
``y = ((-ln(q))**(-xi) - 1) / xi`` for GEV, with the Gumbel limit at ``xi = 0``.
The fitted quantile is ``x_T = loc + scale * y``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from hydro_freq import distributions
from hydro_freq.data import validate_ams
from hydro_freq.estimation import Fit

# Convenience list only: it is not claimed to be HYFRAN's default.
DEFAULT_RETURN_PERIODS: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)

RETURN_PERIOD_COLUMNS = (
    "return_period_years",
    "non_exceedance_probability",
    "reduced_variate",
    "quantile",
)

ZERO_TOLERANCE = 1e-14


def non_exceedance_probability(return_period: float) -> float:
    """Return ``q = 1 - 1/T`` for a single finite return period ``T > 1``.

    Return periods so large that ``q`` rounds to exactly ``1.0`` in float64 are
    rejected rather than returning an invalid probability.
    """
    t = np.asarray(return_period, dtype=float)
    if t.ndim != 0 or not np.isfinite(t) or t <= 1.0:
        raise ValueError("return period must be a finite scalar greater than 1.")
    q = float(1.0 - 1.0 / float(t))
    if not (0.0 < q < 1.0):
        raise ValueError(
            f"return period T={float(t):.6g} is too large to represent "
            "q = 1 - 1/T strictly between 0 and 1 in float64."
        )
    return q


def validate_return_periods(
    return_periods: Sequence[Any] | None,
) -> np.ndarray:
    """Validate and return a 1-D float array of return periods."""
    if return_periods is None:
        values = np.asarray(DEFAULT_RETURN_PERIODS, dtype=float)
    else:
        values = np.asarray(return_periods, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("return_periods must be a non-empty 1-D sequence.")
    if not np.all(np.isfinite(values)) or not np.all(values > 1.0):
        raise ValueError("every return period must be finite and greater than 1.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        q = 1.0 - 1.0 / values
    bad = values[~((q > 0.0) & (q < 1.0))]
    if bad.size:
        raise ValueError(
            "return period(s) too large to represent q = 1 - 1/T strictly "
            f"between 0 and 1 in float64: {bad.tolist()}"
        )
    return values


def _representable_probabilities(periods: np.ndarray) -> np.ndarray:
    """Return ``q = 1 - 1/T`` and reject unrepresentable endpoints."""
    exceedance = 1.0 / periods
    q = 1.0 - exceedance
    bad = periods[~((q > 0.0) & (q < 1.0))]
    if bad.size:
        raise ValueError(
            "return period(s) too large to represent q = 1 - 1/T strictly "
            f"between 0 and 1 in float64: {bad.tolist()}"
        )
    return q


def reduced_variates(periods: np.ndarray, fit: Fit) -> np.ndarray:
    """Reduced variates for validated return periods under ``fit``'s distribution.

    Extreme-value families use the closed form based on
    ``-log1p(-1/T)``, avoiding loss of precision when forming
    ``q = 1 - 1/T``.  Other families derive the reduced variate from their
    quantile function.  Log families use log-space z-scores rather than
    ``(quantile - loc) / scale``.
    """
    values = validate_return_periods(periods)
    if fit.family in {"gumbel", "gev"}:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            y = -np.log1p(-1.0 / values)
            xi = float(fit.shape)
            if abs(xi) < 1e-14:
                result = -np.log(y)
            else:
                result = np.expm1(-xi * np.log(y)) / xi
        return np.asarray(result, dtype=float)
    q = _representable_probabilities(values)
    return distributions.reduced_variates(q, fit)


def return_period_table(
    fit: Fit,
    return_periods: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Build a return-period table for a fitted Gumbel or GEV distribution.

    Rows are sorted by increasing return period.  The stable ``log1p`` form is
    used for ``q = 1 - 1/T``.  Quantiles must be non-decreasing as ``T``
    increases; a violation raises an error rather than being reported silently.
    Non-finite reduced variates or quantiles also raise an error.

    Parameters
    ----------
    fit:
        Fitted parameters from :mod:`hydro_freq.estimation`.
    return_periods:
        User-supplied return periods.  If omitted, ``DEFAULT_RETURN_PERIODS``
        is used as a convenience (not as a HYFRAN default).

    Returns
    -------
    pandas.DataFrame
        Columns: ``return_period_years``, ``non_exceedance_probability``,
        ``reduced_variate``, ``quantile``.
    """
    periods = np.sort(validate_return_periods(return_periods))
    q = _representable_probabilities(periods)
    reduced = reduced_variates(periods, fit)
    quantiles = distributions.quantiles(q, fit)

    if not np.all(np.isfinite(reduced)):
        raise RuntimeError(
            "reduced variates are not finite for the requested return periods."
        )
    if not np.all(np.isfinite(quantiles)):
        raise RuntimeError(
            "quantiles are not finite for the requested return periods."
        )
    if np.any(np.diff(quantiles) < 0.0):
        raise RuntimeError("quantiles are not non-decreasing in return period.")

    return pd.DataFrame(
        {
            "return_period_years": periods,
            "non_exceedance_probability": q,
            "reduced_variate": reduced,
            "quantile": quantiles,
        },
        columns=list(RETURN_PERIOD_COLUMNS),
    )


def observed_value_probabilities(values: Sequence[Any], fit: Fit) -> pd.DataFrame:
    """Fitted non-exceedance/exceedance probabilities and return periods.

    These are fitted probabilities for each observed value, in input order.
    They are distinct from empirical plotting positions (see
    :mod:`hydro_freq.plotting_positions`).
    """
    x = validate_ams(values, label="values")
    fitted_cdf = np.asarray(
        distributions.cdf(x, fit.loc, fit.scale, fit.shape, family=fit.family),
        dtype=float,
    )
    fitted_sf = np.asarray(
        distributions.sf(x, fit.loc, fit.scale, fit.shape, family=fit.family),
        dtype=float,
    )
    return pd.DataFrame(
        {
            "observed_value": x,
            "non_exceedance_probability": fitted_cdf,
            "exceedance_probability": fitted_sf,
            "return_period_years": 1.0 / fitted_sf,
        }
    )
