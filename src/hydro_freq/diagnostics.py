"""Goodness-of-fit statistics and bootstrap calibration for fitted distributions.

Kolmogorov-Smirnov ``D``, Anderson-Darling ``A^2`` and Pearson's chi-square
``X^2`` are computed against the *fitted* distribution.  Ordinary one-sample
p-values are not calibrated when the parameters came from the same sample, so
all p-values use a parametric bootstrap that simulates from the fitted
distribution and refits the same estimator.

The chi-square bins are explicit: they are equal-probability bins whose inner
edges are the fitted quantiles ``F^-1(j / k)``.  Every bin then has expected
count ``n / k`` under the fitted model, for every supported family.  The
reported degrees of freedom are ``k - 1 - n_parameters``; they are reported for
transparency, but the p-value comes from the bootstrap, not the asymptotic
chi-square distribution.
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
DEFAULT_N_BINS = 10
"""Default number of equal-probability chi-square bins when not specified."""
MIN_EXPECTED_COUNT = 5.0
"""Below this expected count per bin, the asymptotic approximation is flagged."""
P_VALUE_METHOD = "parametric bootstrap"
"""Documented p-value method for every statistic in this module."""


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
    """Anderson-Darling ``A^2`` for a fitted distribution.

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


@dataclass(frozen=True)
class ChiSquareBins:
    """Explicit equal-probability binning used by the chi-square statistic."""

    edges: np.ndarray
    """Internal bin edges (the first and last bins extend to +/- infinity)."""
    observed: np.ndarray
    """Observed count in each bin."""
    expected: np.ndarray
    """Expected count in each bin (``n / n_bins``)."""
    n_bins: int
    degrees_of_freedom: int
    expected_count_per_bin: float
    low_expected_count: bool


def resolve_n_bins(n: int, n_parameters: int, n_bins: int | None) -> int:
    """Resolve and validate the chi-square bin count for a fitted sample.

    ``n_bins=None`` uses :data:`DEFAULT_N_BINS`, reduced only when the sample is
    too small for that many bins or for at least one degree of freedom.  An
    explicit ``n_bins`` is validated strictly and is never silently changed.
    """
    if isinstance(n_bins, bool) or not (
        n_bins is None or isinstance(n_bins, (int, np.integer))
    ):
        raise TypeError("n_bins must be an integer or None.")
    minimum = n_parameters + 2  # df = k - 1 - n_parameters >= 1
    if n_bins is None:
        if n <= minimum:
            raise ValueError(
                f"chi-square goodness-of-fit needs more than {minimum} observations "
                f"for a {n_parameters}-parameter distribution; got n={n}."
            )
        return min(DEFAULT_N_BINS, n - 1)
    bins = int(n_bins)
    if bins < 2:
        raise ValueError("n_bins must be at least 2.")
    if bins >= n:
        raise ValueError(f"n_bins={bins} must be smaller than the sample size n={n}.")
    if bins - 1 - n_parameters < 1:
        raise ValueError(
            f"n_bins={bins} gives {bins - 1 - n_parameters} degrees of freedom "
            f"for a {n_parameters}-parameter distribution; at least 1 is required."
        )
    return bins


def chi_square_bins(
    values: Sequence[Any], fit: Fit, *, n_bins: int | None = None
) -> ChiSquareBins:
    """Build explicit equal-probability bins under ``fit`` and count observations.

    Inner edges are the fitted quantiles at ``j / n_bins``.  A value exactly on
    an edge is assigned to the bin to its right (``searchsorted`` with
    ``side="right"``).  Each bin has expected count ``n / n_bins`` because the
    fitted CDF assigns probability ``1 / n_bins`` to every bin.
    """
    x = validate_ams(values, label="values")
    loc, scale = validate_parameters(fit.loc, fit.scale)
    bins = resolve_n_bins(x.size, fit.n_parameters, n_bins)
    probabilities = np.arange(1, bins, dtype=float) / bins
    edges = np.asarray(
        distributions.ppf(
            probabilities, loc, scale, fit.shape, family=fit.family
        ),
        dtype=float,
    )
    if (
        edges.ndim != 1
        or edges.size != bins - 1
        or not np.all(np.isfinite(edges))
        or not np.all(np.diff(edges) > 0.0)
    ):
        raise ValueError(
            "Could not build finite, strictly increasing chi-square bin edges "
            "from the fitted distribution; check the fitted parameters."
        )
    observed = np.bincount(np.searchsorted(edges, x, side="right"), minlength=bins)
    expected = np.full(bins, x.size / bins, dtype=float)
    degrees_of_freedom = bins - 1 - fit.n_parameters
    return ChiSquareBins(
        edges=edges,
        observed=observed,
        expected=expected,
        n_bins=bins,
        degrees_of_freedom=degrees_of_freedom,
        expected_count_per_bin=float(x.size / bins),
        low_expected_count=bool(x.size / bins < MIN_EXPECTED_COUNT),
    )


def chi_square_statistic(
    values: Sequence[Any], fit: Fit, *, n_bins: int | None = None
) -> float:
    """Pearson's ``X^2 = sum((observed - expected)^2 / expected)`` statistic."""
    bins = chi_square_bins(values, fit, n_bins=n_bins)
    return float(np.sum((bins.observed - bins.expected) ** 2 / bins.expected))


def _statistic_function(name: str) -> Any:
    try:
        return STATISTICS[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown statistic {name!r}; choose from {sorted(STATISTICS)}."
        ) from exc


STATISTICS = {
    "ks": kolmogorov_smirnov_statistic,
    "anderson_darling": anderson_darling_statistic,
    "chi2": chi_square_statistic,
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
    n_bins: int | None = None
    degrees_of_freedom: int | None = None
    expected_count_per_bin: float | None = None
    low_expected_count: bool = False
    p_value_method: str = P_VALUE_METHOD
    n_skipped: int = 0


def _observed_gof(
    values: Sequence[Any],
    fit: Fit,
    statistic: str,
    n_bins: int | None,
) -> tuple[float, dict[str, Any]]:
    """Validate and compute the observed statistic before any refits."""
    statistic_function = _statistic_function(statistic)
    kwargs = {"n_bins": n_bins} if statistic == "chi2" else {}
    observed = float(statistic_function(values, fit, **kwargs))
    if not np.isfinite(observed):
        raise ValueError(
            f"Observed {statistic} statistic is not finite; check the sample and fit."
        )
    metadata: dict[str, Any] = {}
    if statistic == "chi2":
        bins = chi_square_bins(values, fit, n_bins=n_bins)
        metadata = {
            "n_bins": bins.n_bins,
            "degrees_of_freedom": bins.degrees_of_freedom,
            "expected_count_per_bin": bins.expected_count_per_bin,
            "low_expected_count": bins.low_expected_count,
        }
    return observed, metadata


def _gof_result_from_refits(
    values: Sequence[Any],
    fit: Fit,
    statistic: str,
    refits: Any,
    n_bootstrap: int,
    random_state: int,
    *,
    n_bins: int | None = None,
    observed: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> GOFResult:
    """Build one GOF result from an already generated set of bootstrap refits."""
    statistic_function = _statistic_function(statistic)
    kwargs = {"n_bins": n_bins} if statistic == "chi2" else {}
    if observed is None or metadata is None:
        observed, metadata = _observed_gof(values, fit, statistic, n_bins)

    replicate_statistics: list[float] = []
    failed_statistics = 0
    for sample, refit in refits.replicates:
        try:
            value = float(statistic_function(sample, refit, **kwargs))
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            failed_statistics += 1
            continue
        if not np.isfinite(value):
            failed_statistics += 1
            continue
        replicate_statistics.append(value)
    if not replicate_statistics:
        raise RuntimeError(
            f"bootstrap goodness-of-fit: no replicate {statistic} statistic "
            "could be evaluated."
        )
    ensure_enough_successes(
        replicate_statistics,
        n_bootstrap,
        context=f"bootstrap {statistic} statistic",
    )
    statistics_array = np.asarray(replicate_statistics, dtype=float)
    extreme = int(np.count_nonzero(statistics_array >= observed))
    p_value = (1.0 + extreme) / (1.0 + statistics_array.size)
    return GOFResult(
        statistic=statistic,
        statistic_value=observed,
        p_value=p_value,
        estimator=fit.method,
        n_bootstrap=n_bootstrap,
        n_successful=int(statistics_array.size),
        n_failed=int(refits.n_failed + failed_statistics),
        n_skipped=int(getattr(refits, "n_skipped", 0)),
        random_state=random_state,
        **metadata,
    )


def bootstrap_gof_pvalue(
    values: Sequence[Any],
    fit: Fit,
    *,
    statistic: str = "ks",
    n_bootstrap: int = 1000,
    random_state: int = 0,
    n_bins: int | None = None,
) -> GOFResult:
    """Compute a parametric-bootstrap p-value for ``statistic``.

    Each replicate is simulated from the fitted distribution at the observed
    sample size, refitted with ``fit.method`` (never a substitute estimator),
    and the statistic is recomputed from that same replicate.  The p-value is
    ``(1 + #{statistic_replicate >= statistic_observed}) / (1 + n_successful)``.
    ``n_bins`` applies only to ``"chi2"`` and controls its explicit binning.
    """
    _statistic_function(statistic)
    validate_bootstrap_settings(n_bootstrap, random_state)
    observed, metadata = _observed_gof(values, fit, statistic, n_bins)
    refits = bootstrap_refits(fit, n_bootstrap, random_state)
    ensure_enough_successes(
        refits.replicates, n_bootstrap, context="bootstrap goodness-of-fit"
    )
    return _gof_result_from_refits(
        values,
        fit,
        statistic,
        refits,
        n_bootstrap,
        random_state,
        n_bins=n_bins,
        observed=observed,
        metadata=metadata,
    )


def goodness_of_fit(
    values: Sequence[Any],
    fit: Fit,
    *,
    n_bootstrap: int = 1000,
    random_state: int = 0,
    n_bins: int | None = None,
) -> dict[str, GOFResult]:
    """Compute KS, Anderson-Darling and chi-square with identical bootstrap settings.

    One set of refits is shared by all statistics.  Because each statistic uses
    the same seed and sample size, this gives exactly the same KS/AD results as
    generating refits separately, without tripling the refit cost.

    Each statistic is evaluated independently.  In particular, a short sample
    for which chi-square bins cannot be formed still returns calibrated KS and
    Anderson-Darling results, with ``"chi2"`` omitted rather than failing the
    whole call.
    """
    validate_bootstrap_settings(n_bootstrap, random_state)
    calculation_errors = (ValueError, TypeError, RuntimeError, ArithmeticError)
    prepared: dict[str, tuple[float, dict[str, Any]]] = {}
    unavailable: list[str] = []
    for name in STATISTICS:
        try:
            prepared[name] = _observed_gof(values, fit, name, n_bins)
        except calculation_errors as exc:
            unavailable.append(f"{name}: {exc}")
    if not prepared:
        raise ValueError(
            "No goodness-of-fit statistic could be computed: "
            + "; ".join(unavailable)
        )

    refits = bootstrap_refits(fit, n_bootstrap, random_state)
    ensure_enough_successes(
        refits.replicates, n_bootstrap, context="bootstrap goodness-of-fit"
    )
    results: dict[str, GOFResult] = {}
    bootstrap_unavailable: list[str] = []
    for name, (observed, metadata) in prepared.items():
        try:
            results[name] = _gof_result_from_refits(
                values,
                fit,
                name,
                refits,
                n_bootstrap,
                random_state,
                n_bins=n_bins,
                observed=observed,
                metadata=metadata,
            )
        except calculation_errors as exc:
            bootstrap_unavailable.append(f"{name}: {exc}")
    if not results:
        raise RuntimeError(
            "No bootstrap goodness-of-fit statistic could be evaluated: "
            + "; ".join(bootstrap_unavailable)
        )
    return results
