"""Pearson III estimation: MoM, MLE and PWM/L-moments.

Verified relations (shape ``gamma`` is the population skewness, matching
SciPy): ``tau3 = gamma / 6`` and, for ``alpha = 4 / gamma**2``,
``lambda2 / sigma = Gamma(alpha + 0.5) / (Gamma(alpha) * sqrt(pi * alpha))``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import pearson3
from scipy.stats import skew as sample_skew

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters

SKEW_BOUND = 10.0
ZERO_TOLERANCE = 1e-10
MLE_SKEW_BOUND = 2.0
""" Interior skewness limit for Pearson III MLE.

For ``|gamma| > 2`` the Pearson III density diverges at its support edge, so
the likelihood has no finite maximum.  ``|gamma| = 2`` is the finite boundary
case (a shifted exponential); the boundary is still excluded because MLE can
sit on the support edge there.  MLE therefore searches only for an interior
local maximum with ``|gamma| < 2``.  Other estimators keep the wider
``SKEW_BOUND`` used for validation.
"""
MLE_START_SKEWS = (-1.9, -1.0, -0.5, 0.0, 0.5, 1.0, 1.9)
""" Starting skews for the multi-start interior search."""
FEASIBILITY_MARGIN = 1e-3
""" How far inside the support a MoM start is nudged, as a fraction of scale."""


@dataclass(frozen=True)
class Pearson3Fit:
    """Result of fitting a Pearson III distribution to an AMS."""

    loc: float
    scale: float
    shape: float
    method: str
    sample_size: int
    converged: bool | None = None
    optimiser_message: str | None = None
    log_likelihood: float | None = None

    @property
    def family(self) -> str:
        return "pearson3"

    @property
    def n_parameters(self) -> int:
        return 3


def _log_likelihood_array(x: np.ndarray, loc: float, scale: float, gamma: float) -> float:
    return float(np.sum(pearson3.logpdf(x, gamma, loc=loc, scale=scale)))


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """Pearson III log-likelihood of a validated sample."""
    x = validate_ams(values, label="values")
    loc, scale = validate_parameters(loc, scale)
    if not np.isfinite(shape) or abs(shape) > SKEW_BOUND:
        raise ValueError("Pearson III skewness must be finite and within +/-10.")
    return _log_likelihood_array(x, loc, scale, float(shape))


def _lambda2_scale(gamma: float) -> float:
    """Theoretical lambda2 of a standardised Pearson III with skewness gamma."""
    alpha = 4.0 / gamma**2
    return float(
        np.exp(gammaln(alpha + 0.5) - gammaln(alpha)) / np.sqrt(np.pi * alpha)
    )


def _support_contains_sample(
    x: np.ndarray, loc: float, scale: float, gamma: float
) -> bool:
    """Whether every observation lies strictly inside the Pearson III support."""
    if abs(gamma) <= ZERO_TOLERANCE:
        return True
    edge = loc - 2.0 * scale / gamma
    if gamma > 0:
        return bool(np.all(x > edge))
    return bool(np.all(x < edge))


def _method_of_moments_candidate(values: Sequence[Any]) -> tuple[np.ndarray, Pearson3Fit]:
    """Compute the MoM fit without requiring its support to contain the sample.

    MLE uses this candidate as a starting point and nudges it inside the
    support with :func:`_feasible_start`; the public MoM estimator additionally
    rejects candidates whose support excludes observations.
    """
    x = validate_ams(values)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = float(np.mean(x))
        scale = float(np.std(x, ddof=0))
        if scale <= 0:
            raise ValueError("Pearson III MoM requires a non-constant sample.")
        gamma = float(sample_skew(x, bias=True))
    if not (np.isfinite(mean) and np.isfinite(scale)):
        raise ValueError("Pearson III MoM produced non-finite moments.")
    if not np.isfinite(gamma):
        raise ValueError("Pearson III MoM produced a non-finite skewness.")
    if abs(gamma) > SKEW_BOUND:
        raise ValueError("Sample skewness is too extreme for Pearson III MoM.")
    loc, scale = validate_parameters(mean, scale)
    fit = Pearson3Fit(
        loc=loc, scale=scale, shape=gamma, method="mom", sample_size=x.size
    )
    return x, fit


def method_of_moments(values: Sequence[Any]) -> Pearson3Fit:
    """Fit Pearson III by matching mean, variance and skewness (`ddof=0`)."""
    x, fit = _method_of_moments_candidate(values)
    if not _support_contains_sample(x, fit.loc, fit.scale, fit.shape):
        raise ValueError(
            "Pearson III MoM produced a fit whose support excludes observations."
        )
    return fit


def _feasible_start(x: np.ndarray, start: Pearson3Fit) -> np.ndarray:
    """Return a MoM-based start whose support contains every observation.

    Pearson III support is ``x > loc - 2 * scale / gamma`` for positive skew
    and ``x < loc - 2 * scale / gamma`` for negative skew.  MoM can place the
    edge inside the sample, which makes the log-likelihood non-finite at the
    start and stalls a gradient optimiser.  Nudge ``loc`` just outside the
    extreme observation, leaving scale and skew at their MoM values.
    """
    loc, scale, gamma = float(start.loc), float(start.scale), float(start.shape)
    if abs(gamma) > ZERO_TOLERANCE:
        edge = loc - 2.0 * scale / gamma
        gap = FEASIBILITY_MARGIN * scale
        if gamma > 0 and x.min() <= edge:
            loc = float(x.min()) + gap
        elif gamma < 0 and x.max() >= edge:
            loc = float(x.max()) - gap
    return np.array([loc, np.log(scale), gamma], dtype=float)


def maximum_likelihood(values: Sequence[Any]) -> Pearson3Fit:
    """Fit Pearson III by interior MLE over ``(loc, log(scale), skew)``.

    The likelihood is unbounded at the support edge for ``|skew| >= 2``, so
    this searches for an interior local maximum with ``|skew| < 2`` using
    multi-start Nelder-Mead, which tolerates the sharp support boundary.  The
    method-of-moments fit is nudged into a feasible start if MoM excludes a
    data point.  A result is accepted only if it is finite, beats that feasible
    start and is not on the skewness boundary; otherwise ``RuntimeError`` is
    raised rather than reporting a stalled optimiser as convergence.
    """
    x, start = _method_of_moments_candidate(values)
    x0 = _feasible_start(x, start)

    def negative_log_likelihood(theta: np.ndarray) -> float:
        loc, log_scale, gamma = float(theta[0]), float(theta[1]), float(theta[2])
        if abs(gamma) >= MLE_SKEW_BOUND:
            return 1e100
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scale = float(np.exp(log_scale))
                if not np.isfinite(scale) or scale <= 0.0:
                    return 1e100
                value = _log_likelihood_array(x, loc, scale, gamma)
        except (ValueError, TypeError, ArithmeticError):
            return 1e100
        return -value if np.isfinite(value) else 1e100

    start_value = negative_log_likelihood(x0)
    trials: list[tuple[float, np.ndarray]] = []
    for gamma0 in dict.fromkeys((*MLE_START_SKEWS, float(start.shape))):
        if abs(gamma0) >= MLE_SKEW_BOUND:
            continue
        trial = x0.copy()
        trial[2] = gamma0
        trials.append((float(gamma0), trial))
    if not np.isfinite(start_value) or start_value >= 1e90:
        trial_values = [negative_log_likelihood(trial) for _, trial in trials]
        finite_trials = [value for value in trial_values if value < 1e90]
        start_value = min(finite_trials) if finite_trials else 1e100

    best: Any = None
    for _, trial in trials:
        result = minimize(
            negative_log_likelihood,
            x0=trial,
            method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10},
        )
        # Only a successful optimiser result is accepted; a stalled run must
        # not be reported as an MLE merely because it has the lowest value.
        if not result.success:
            continue
        if (
            not np.all(np.isfinite(result.x))
            or not np.isfinite(result.fun)
            or result.fun >= 1e90
        ):
            continue
        if best is None or result.fun < best.fun:
            best = result

    if best is None:
        raise RuntimeError(
            "Pearson III MLE found no successful finite interior likelihood "
            "with |skew| < 2."
        )
    loc = float(best.x[0])
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.exp(best.x[1]))
    gamma = float(best.x[2])
    validate_parameters(loc, scale)
    if not np.isfinite(gamma) or abs(gamma) >= MLE_SKEW_BOUND:
        raise RuntimeError(
            "Pearson III MLE stopped outside the allowed interior skew range."
        )
    if not _support_contains_sample(x, loc, scale, gamma):
        raise RuntimeError(
            "Pearson III MLE produced parameters whose support excludes "
            "sample observations."
        )
    likelihood = _log_likelihood_array(x, loc, scale, gamma)
    if not np.isfinite(likelihood) or likelihood <= -start_value + 1e-6:
        raise RuntimeError(
            "Pearson III MLE did not improve on the feasible method-of-moments "
            "start; no interior maximum was found."
        )
    if abs(gamma) >= MLE_SKEW_BOUND - 1e-4:
        raise RuntimeError(
            "Pearson III MLE reached the |skew| = 2 boundary, where the "
            "density reaches its support edge (and is unbounded beyond "
            "|skew| > 2); no interior maximum exists in the allowed "
            "|skew| < 2 region."
        )
    return Pearson3Fit(
        loc=loc,
        scale=scale,
        shape=gamma,
        method="mle",
        sample_size=x.size,
        converged=bool(best.success),
        optimiser_message=str(best.message),
        log_likelihood=likelihood,
    )


def probability_weighted_moments(values: Sequence[Any]) -> Pearson3Fit:
    """Fit Pearson III from L-moments using ``tau3 = gamma / 6``."""
    x = validate_ams(values)
    x_sorted = np.sort(x)
    n = x.size
    j = np.arange(n, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b0 = float(np.mean(x_sorted))
        b1 = float(np.mean((j / (n - 1.0)) * x_sorted))
        b2 = float(np.mean((j * (j - 1.0) / ((n - 1.0) * (n - 2.0))) * x_sorted))
        l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
        if l2 <= 0:
            raise ValueError("Pearson III PWM requires a positive L2 moment.")
        gamma = 6.0 * l3 / l2
        if not np.isfinite(gamma):
            raise ValueError("Pearson III PWM produced a non-finite skewness.")
        if abs(gamma) < ZERO_TOLERANCE:
            # gamma = 0 is the Normal limit: lambda2/sigma = 1/sqrt(pi).
            scale = l2 * np.sqrt(np.pi)
        else:
            if abs(gamma) >= SKEW_BOUND:
                raise ValueError("Sample L-skewness is too extreme for Pearson III PWM.")
            scale = l2 / _lambda2_scale(gamma)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Pearson III PWM produced a non-positive scale.")
    try:
        loc, scale = validate_parameters(l1, scale)
    except ValueError as exc:
        raise ValueError(f"Pearson III PWM produced non-finite parameters: {exc}") from exc
    if not _support_contains_sample(x, loc, scale, gamma):
        raise ValueError(
            "Pearson III PWM produced a fit whose support excludes observations."
        )
    return Pearson3Fit(loc=loc, scale=scale, shape=gamma, method="pwm", sample_size=n)


PEARSON3_ESTIMATORS: dict[str, Callable[[Sequence[Any]], Pearson3Fit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_pearson3(values: Sequence[Any], method: str) -> Pearson3Fit:
    """Dispatch to a named Pearson III estimator."""
    try:
        estimator = PEARSON3_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(PEARSON3_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "Pearson3Fit", "PEARSON3_ESTIMATORS", "fit_pearson3", "log_likelihood",
    "method_of_moments", "maximum_likelihood", "probability_weighted_moments",
]
