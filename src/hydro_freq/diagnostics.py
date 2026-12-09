"""Goodness-of-fit statistics and bootstrap calibration for fitted Gumbel.

Kolmogorov-Smirnov ``D`` and Anderson-Darling ``A^2`` are computed against the
*fitted* Gumbel CDF.  Ordinary one-sample p-values are not calibrated when the
parameters came from the same sample, so p-values use a parametric bootstrap
that simulates from the fitted distribution and refits the same estimator.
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
from hydro_freq import distributions
from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters
from hydro_freq.estimation import Fit

_PROBABILITY_FLOOR = np.finfo(float).eps


def kolmogorov_smirnov_statistic(
    values: Sequence[Any], fit: Fit
) -> float:
    """One-sample KS statistic ``D = max(D+, D-)`` against the fitted CDF."""
    x = np.sort(validate_ams(values, label="values"))
    loc, scale = validate_parameters(fit.loc, fit.scale)
    f = np.asarray(
        distributions.cdf(x, loc, scale, fit.shape, family=fit.family), dtype=float
    )
    n = x.size
    i = np.arange(1, n + 1, dtype=float)
    d_plus = np.max(i / n - f)
    d_minus = np.max(f - (i - 1.0) / n)
    return float(max(d_plus, d_minus))


def anderson_darling_statistic(
    values: Sequence[Any], fit: Fit
) -> float:
    """Anderson-Darling ``A^2`` for a fitted Gumbel distribution.

    ``A^2 = -n - (1/n) * sum((2i-1) * [ln F_i + ln(1 - F_{n+1-i})])``.
    Probabilities are floored at machine epsilon to keep logarithms finite in
    extreme tails; this only affects values already at the numerical limit.
    """
    x = np.sort(validate_ams(values, label="values"))
    loc, scale = validate_parameters(fit.loc, fit.scale)
    f = np.clip(
        np.asarray(
            distributions.cdf(x, loc, scale, fit.shape, family=fit.family),
            dtype=float,
        ),
        _PROBABILITY_FLOOR,
        1.0 - _PROBABILITY_FLOOR,
    )
    n = x.size
    i = np.arange(1, n + 1, dtype=float)
    statistic = -n - np.sum((2.0 * i - 1.0) * (np.log(f) + np.log1p(-f[::-1]))) / n
    return float(statistic)


STATISTICS = {
    "ks": kolmogorov_smirnov_statistic,
    "anderson_darling": anderson_darling_statistic,
}


@dataclass(frozen=True)
class GOFResult:
    """A goodness-of-fit statistic with its bootstrap calibration settings."""

    statistic: str
    statistic_value: float
    p_value: float
    estimator: str
    n_bootstrap: int
    n_successful: int
    n_failed: int
    random_state: int


def bootstrap_gof_pvalue(
    values: Sequence[Any],
    fit: Fit,
    *,
    statistic: str = "ks",
    n_bootstrap: int = 1000,
    random_state: int = 0,
) -> GOFResult:
    """Compute a parametric-bootstrap p-value for ``statistic``.

    Each replicate is simulated from the fitted Gumbel at the observed sample
    size, refitted with ``fit.method`` (never a substitute estimator), and the
    statistic is recomputed from that same replicate.  The p-value is
    ``(1 + #{statistic_replicate >= statistic_observed}) / (1 + n_successful)``.
    """
    try:
        statistic_function = STATISTICS[statistic]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown statistic {statistic!r}; choose from {sorted(STATISTICS)}."
        ) from exc
    validate_bootstrap_settings(n_bootstrap, random_state)

    observed = float(statistic_function(values, fit))
    refits = bootstrap_refits(fit, n_bootstrap, random_state)
    ensure_enough_successes(
        refits.replicates, n_bootstrap, context="bootstrap goodness-of-fit"
    )

    replicate_statistics = np.array(
        [
            statistic_function(sample, refit)
            for sample, refit in refits.replicates
        ]
    )
    extreme = int(np.count_nonzero(replicate_statistics >= observed))
    p_value = (1.0 + extreme) / (1.0 + len(refits.replicates))
    return GOFResult(
        statistic=statistic,
        statistic_value=observed,
        p_value=p_value,
        estimator=fit.method,
        n_bootstrap=n_bootstrap,
        n_successful=len(refits.replicates),
        n_failed=refits.n_failed,
        random_state=random_state,
    )


def goodness_of_fit(
    values: Sequence[Any],
    fit: Fit,
    *,
    n_bootstrap: int = 1000,
    random_state: int = 0,
) -> dict[str, GOFResult]:
    """Compute KS and Anderson-Darling results with identical bootstrap settings."""
    return {
        name: bootstrap_gof_pvalue(
            values,
            fit,
            statistic=name,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        for name in STATISTICS
    }
