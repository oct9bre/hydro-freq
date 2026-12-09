"""Parametric-bootstrap percentile confidence intervals for quantiles.

Procedure: fit the selected estimator to the observed AMS, simulate
same-size samples from the fitted Gumbel, refit the *same* estimator, compute
the requested return-period quantiles for each replicate, and take percentile
bounds at the requested confidence level.  These are bootstrap percentile
intervals; they are not HYFRAN intervals unless that method is verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from hydro_freq._bootstrap import (
    bootstrap_refits,
    ensure_enough_successes,
    validate_bootstrap_settings,
)
from hydro_freq.analysis import reduced_variates, validate_return_periods
from hydro_freq.estimation import Fit

METHOD_LABEL = "parametric bootstrap percentile"


@dataclass(frozen=True)
class BootstrapCIResult:
    """Percentile confidence intervals for return-period quantiles."""

    return_periods: np.ndarray
    point_estimates: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence_level: float
    estimator: str
    method_label: str
    n_bootstrap: int
    n_successful: int
    n_failed: int
    random_state: int


def bootstrap_quantile_intervals(
    fit: Fit,
    return_periods: Sequence[Any] | None = None,
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    random_state: int = 0,
) -> BootstrapCIResult:
    """Compute percentile intervals for fitted return-period quantiles.

    Parameters
    ----------
    fit:
        Original fit; its ``method`` selects the refit estimator.
    return_periods:
        User-supplied periods, sorted ascending.  Defaults to the convenience
        list in :mod:`hydro_freq.analysis`.
    confidence_level:
        Finite value strictly between 0 and 1.
    n_bootstrap, random_state:
        Explicit replicate count and integer seed.

    Returns
    -------
    BootstrapCIResult
        Lower/upper arrays aligned with ``return_periods`` plus full settings.
    """
    validate_bootstrap_settings(n_bootstrap, random_state)
    level = np.asarray(confidence_level, dtype=float)
    if level.ndim != 0 or not np.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be a finite scalar strictly between 0 and 1.")

    periods = np.sort(validate_return_periods(return_periods))
    reduced_variate = reduced_variates(periods, fit)
    point_estimates = fit.loc + fit.scale * reduced_variate

    refits = bootstrap_refits(fit, n_bootstrap, random_state)
    ensure_enough_successes(
        refits.replicates, n_bootstrap, context="bootstrap quantile intervals"
    )

    quantiles = np.array(
        [
            refit.loc + refit.scale * reduced_variate
            for _, refit in refits.replicates
        ]
    )
    tail = (1.0 - float(level)) / 2.0
    lower = np.quantile(quantiles, tail, axis=0)
    upper = np.quantile(quantiles, 1.0 - tail, axis=0)
    if np.any(lower > upper):
        raise RuntimeError("bootstrap percentile bounds are not ordered.")

    return BootstrapCIResult(
        return_periods=periods,
        point_estimates=point_estimates,
        lower=lower,
        upper=upper,
        confidence_level=float(level),
        estimator=fit.method,
        method_label=METHOD_LABEL,
        n_bootstrap=n_bootstrap,
        n_successful=len(refits.replicates),
        n_failed=refits.n_failed,
        random_state=random_state,
    )
