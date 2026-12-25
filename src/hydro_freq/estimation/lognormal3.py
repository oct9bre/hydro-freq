"""Three-parameter Log-Normal estimation: MoM, MLE and PWM/L-moments.

Parameters: ``loc = tau`` (threshold), ``scale = exp(mu)``, ``shape = sigma``.
The L-moment relation uses the verified PWM formulas
``beta_r = exp(r^2 s^2 / 2) * Phi_2(...)`` for the unit log-normal, giving
``lambda2 = exp(s^2/2) * (2 Phi(s/sqrt(2)) - 1)`` and a solved ``tau3(s)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import ndtr
from scipy.stats import lognorm, multivariate_normal
from scipy.stats import skew as sample_skew

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters
from hydro_freq.distributions.lognormal3 import validate_shape

SIGMA_BOUND = 5.0


@dataclass(frozen=True)
class Lognormal3Fit:
    """Result of fitting a three-parameter Log-Normal distribution."""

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
        return "lognormal3"

    @property
    def n_parameters(self) -> int:
        return 3


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """Three-parameter Log-Normal log-likelihood."""
    loc, scale = validate_parameters(loc, scale)
    shape = validate_shape(shape)
    x = validate_ams(values, label="values")
    if not np.all(x > loc):
        raise ValueError("Log-Normal 3P requires values strictly above the threshold loc.")
    return float(np.sum(lognorm.logpdf(x, shape, loc=loc, scale=scale)))


def _skew_from_sigma(sigma: float) -> float:
    """Population skewness of a two-parameter Log-Normal with sd ``sigma``."""
    w = np.exp(sigma**2)
    return float((w + 2.0) * np.sqrt(w - 1.0))


def _tau3_from_sigma(sigma: float) -> float:
    """Theoretical L-skewness of a two-parameter Log-Normal."""
    a = sigma / np.sqrt(2.0)
    cov = [[1.0, 0.5], [0.5, 1.0]]
    beta0 = np.exp(sigma**2 / 2.0)
    beta1 = beta0 * ndtr(a)
    beta2 = beta0 * multivariate_normal.cdf([a, a], mean=[0.0, 0.0], cov=cov)
    l2 = 2.0 * beta1 - beta0
    l3 = 6.0 * beta2 - 6.0 * beta1 + beta0
    return float(l3 / l2)


def _l2_std(sigma: float) -> float:
    """lambda2 of a standard (scale = 1, threshold = 0) Log-Normal."""
    a = sigma / np.sqrt(2.0)
    return float(np.exp(sigma**2 / 2.0) * (2.0 * ndtr(a) - 1.0))


def method_of_moments(values: Sequence[Any]) -> Lognormal3Fit:
    """Fit by matching mean, variance and skewness of the shifted log-normal."""
    x = validate_ams(values)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = float(np.mean(x))
        variance = float(np.mean((x - mean) ** 2))
        observed_skew = float(sample_skew(x, bias=True))
    if not (np.isfinite(mean) and np.isfinite(variance)):
        raise ValueError("Log-Normal 3P MoM produced non-finite moments.")
    if variance <= 0:
        raise ValueError("Log-Normal 3P MoM requires a non-constant sample.")
    if not np.isfinite(observed_skew):
        raise ValueError("Log-Normal 3P MoM produced a non-finite skewness.")
    if observed_skew <= 0:
        raise ValueError("Log-Normal 3P MoM requires positive sample skewness.")
    if _skew_from_sigma(SIGMA_BOUND) < observed_skew:
        raise ValueError("Sample skewness is too extreme for Log-Normal 3P MoM.")
    sigma = float(
        brentq(lambda s: _skew_from_sigma(s) - observed_skew, 1e-6, SIGMA_BOUND)
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        w = np.exp(sigma**2)
        exp_mu = float(np.sqrt(variance / ((w - 1.0) * w)))
        tau = mean - exp_mu * np.exp(sigma**2 / 2.0)
    try:
        tau, exp_mu = validate_parameters(tau, exp_mu)
    except ValueError as exc:
        raise ValueError(
            f"Log-Normal 3P MoM produced non-finite parameters: {exc}"
        ) from exc
    sigma = validate_shape(sigma)
    if not tau < float(np.min(x)):
        raise ValueError(
            "Log-Normal 3P MoM produced a threshold not strictly below the sample."
        )
    return Lognormal3Fit(
        loc=tau, scale=exp_mu, shape=sigma, method="mom", sample_size=x.size
    )


_FALLBACK_GAP_FRACTIONS = (0.01, 0.1, 0.5)


def _fallback_mle_starts(x: np.ndarray, minimum: float) -> list[np.ndarray]:
    """Deterministic shifted-log starts used when the MoM start is unavailable."""
    spread = float(np.ptp(x))
    gaps: list[float] = []
    if np.isfinite(spread) and spread > 0.0:
        gaps.extend(spread * fraction for fraction in _FALLBACK_GAP_FRACTIONS)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        std = float(np.std(x, ddof=1))
    if np.isfinite(std) and std > 0.0:
        gaps.extend([0.25 * std, std])
    starts: list[np.ndarray] = []
    seen: set[float] = set()
    for gap in gaps:
        if not np.isfinite(gap) or gap <= 0.0 or gap in seen:
            continue
        seen.add(gap)
        tau = minimum - gap
        shifted = x - tau
        if not np.all(shifted > 0.0) or not np.all(np.isfinite(shifted)):
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            logs = np.log(shifted)
            mu = float(np.mean(logs))
            sigma = float(np.std(logs, ddof=1))
        if not (np.isfinite(mu) and np.isfinite(sigma)):
            continue
        if sigma <= 0.0:
            sigma = 0.5
        sigma = float(min(max(sigma, 1e-3), SIGMA_BOUND * 0.9))
        log_gap = float(np.log(gap))
        if not np.isfinite(log_gap):
            continue
        starts.append(np.array([mu, np.log(sigma), log_gap]))
    return starts


def maximum_likelihood(values: Sequence[Any]) -> Lognormal3Fit:
    """Fit by MLE over ``(mu, log(sigma), tau)`` with ``tau < min(x)``.

    The method-of-moments fit is the primary start.  If it cannot be formed
    (for example because the sample skewness is non-positive) or its optimiser
    run fails, deterministic shifted-log starts are tried and the best valid
    converged result is returned.  Results are accepted only when the
    optimiser succeeded, the parameters and likelihood are finite, the shape
    is strictly inside ``(0, SIGMA_BOUND)``, and the threshold is strictly
    below the sample minimum.
    """
    x = validate_ams(values)
    minimum = float(np.min(x))

    def negative_log_likelihood(theta: np.ndarray) -> float:
        try:
            if not np.all(np.isfinite(theta)):
                return 1e100
            mu = float(theta[0])
            log_sigma = float(theta[1])
            gap = float(theta[2])
            if not (
                np.isfinite(mu) and np.isfinite(log_sigma) and np.isfinite(gap)
            ):
                return 1e100
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                sigma = float(np.exp(log_sigma))
                scale = float(np.exp(mu))
                gap_value = float(np.exp(gap))
            if not (
                np.isfinite(sigma)
                and np.isfinite(scale)
                and np.isfinite(gap_value)
            ):
                return 1e100
            if sigma <= 0.0 or sigma >= SIGMA_BOUND:
                return 1e100
            if scale <= 0.0 or gap_value <= 0.0:
                return 1e100
            tau = minimum - gap_value
            if not np.isfinite(tau) or not tau < minimum:
                return 1e100
            value = log_likelihood(x, tau, scale, sigma)
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            return 1e100
        return -value if np.isfinite(value) else 1e100

    def fit_from_start(initial: np.ndarray) -> Lognormal3Fit:
        result = minimize(
            negative_log_likelihood,
            x0=initial,
            method="Nelder-Mead",
            options={
                "xatol": 1e-8,
                "fatol": 1e-8,
                "maxiter": 4000,
                "maxfev": 4000,
            },
        )
        if not result.success:
            raise RuntimeError(
                f"Log-Normal 3P MLE optimiser failed: {result.message}"
            )
        if (
            not np.all(np.isfinite(result.x))
            or not np.isfinite(result.fun)
            or result.fun >= 1e90
        ):
            raise RuntimeError(
                "Log-Normal 3P MLE did not find a finite feasible solution."
            )
        mu, log_sigma, gap = (float(value) for value in result.x)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sigma = float(np.exp(log_sigma))
            scale = float(np.exp(mu))
            gap_value = float(np.exp(gap))
        if not (
            np.isfinite(sigma)
            and np.isfinite(scale)
            and np.isfinite(gap_value)
        ):
            raise RuntimeError(
                "Log-Normal 3P MLE returned non-finite parameters."
            )
        if not (0.0 < sigma < SIGMA_BOUND):
            raise RuntimeError(
                f"Log-Normal 3P MLE shape {sigma:.6g} is outside the open "
                f"interval (0, {SIGMA_BOUND})."
            )
        if gap_value <= 0.0:
            raise RuntimeError(
                "Log-Normal 3P MLE returned a non-positive threshold gap."
            )
        tau = minimum - gap_value
        if not np.isfinite(tau) or not tau < minimum:
            raise RuntimeError(
                "Log-Normal 3P MLE threshold is not strictly below the sample."
            )
        loc, scale = validate_parameters(tau, scale)
        try:
            likelihood = log_likelihood(x, loc, scale, sigma)
        except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
            raise RuntimeError(
                f"Log-Normal 3P MLE parameters are infeasible: {exc}"
            ) from exc
        if not np.isfinite(likelihood):
            raise RuntimeError(
                "Log-Normal 3P MLE produced a non-finite log-likelihood."
            )
        return Lognormal3Fit(
            loc=loc,
            scale=scale,
            shape=sigma,
            method="mle",
            sample_size=x.size,
            converged=bool(result.success),
            optimiser_message=str(result.message),
            log_likelihood=likelihood,
        )

    errors: list[str] = []
    mom_error: Exception | None = None
    try:
        start = method_of_moments(x)
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        mom_error = exc
    else:
        gap = minimum - start.loc
        if np.isfinite(gap) and gap > 0.0:
            initial = np.array([
                np.log(start.scale),
                np.log(start.shape),
                np.log(gap),
            ])
            try:
                return fit_from_start(initial)
            except (RuntimeError, ValueError) as exc:
                errors.append(f"MoM start: {exc}")
        else:
            errors.append("MoM start: threshold is not strictly below the sample")

    best: Lognormal3Fit | None = None
    for initial in _fallback_mle_starts(x, minimum):
        try:
            candidate = fit_from_start(initial)
        except (RuntimeError, ValueError) as exc:
            errors.append(f"fallback start: {exc}")
            continue
        if (
            best is None
            or (candidate.log_likelihood or -np.inf)
            > (best.log_likelihood or -np.inf)
        ):
            best = candidate
    if best is not None:
        return best
    detail = "; ".join(dict.fromkeys(errors)) or "no feasible starting point"
    if mom_error is not None:
        detail = f"MoM failed ({mom_error}); {detail}"
    raise RuntimeError(f"Log-Normal 3P MLE failed: {detail}")


def probability_weighted_moments(values: Sequence[Any]) -> Lognormal3Fit:
    """Fit by L-moments of the shifted log-normal sample."""
    x = np.sort(validate_ams(values))
    n = x.size
    j = np.arange(n, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b0 = float(np.mean(x))
        b1 = float(np.mean((j / (n - 1.0)) * x))
        b2 = float(np.mean((j * (j - 1.0) / ((n - 1.0) * (n - 2.0))) * x))
        l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
        if not (np.isfinite(l1) and np.isfinite(l2) and np.isfinite(l3)):
            raise ValueError("Log-Normal 3P PWM produced non-finite L-moments.")
        if l2 <= 0:
            raise ValueError("Log-Normal 3P PWM requires a positive L2 moment.")
        tau3 = l3 / l2
    if not np.isfinite(tau3):
        raise ValueError("Log-Normal 3P PWM produced a non-finite L-skewness.")
    if tau3 <= 0 or tau3 >= _tau3_from_sigma(SIGMA_BOUND):
        raise ValueError("Sample L-skewness is outside the Log-Normal 3P PWM range.")
    sigma = float(brentq(lambda s: _tau3_from_sigma(s) - tau3, 1e-4, SIGMA_BOUND))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        exp_mu = l2 / _l2_std(sigma)
        threshold = l1 - exp_mu * np.exp(sigma**2 / 2.0)
    try:
        threshold, exp_mu = validate_parameters(threshold, exp_mu)
    except ValueError as exc:
        raise ValueError(
            f"Log-Normal 3P PWM produced non-finite parameters: {exc}"
        ) from exc
    sigma = validate_shape(sigma)
    if not threshold < float(np.min(x)):
        raise ValueError(
            "Log-Normal 3P PWM produced a threshold not strictly below the sample."
        )
    return Lognormal3Fit(
        loc=threshold, scale=exp_mu, shape=sigma, method="pwm", sample_size=n
    )


LOGNORMAL3_ESTIMATORS: dict[str, Callable[[Sequence[Any]], Lognormal3Fit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_lognormal3(values: Sequence[Any], method: str) -> Lognormal3Fit:
    """Dispatch to a named three-parameter Log-Normal estimator."""
    try:
        estimator = LOGNORMAL3_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(LOGNORMAL3_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "Lognormal3Fit", "LOGNORMAL3_ESTIMATORS", "fit_lognormal3", "log_likelihood",
    "method_of_moments", "maximum_likelihood", "probability_weighted_moments",
]
