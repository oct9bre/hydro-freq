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
    mean, variance = float(np.mean(x)), float(np.mean((x - np.mean(x)) ** 2))
    if variance <= 0:
        raise ValueError("Log-Normal 3P MoM requires a non-constant sample.")
    observed_skew = float(sample_skew(x, bias=True))
    if observed_skew <= 0:
        raise ValueError("Log-Normal 3P MoM requires positive sample skewness.")
    if _skew_from_sigma(SIGMA_BOUND) < observed_skew:
        raise ValueError("Sample skewness is too extreme for Log-Normal 3P MoM.")
    sigma = float(
        brentq(lambda s: _skew_from_sigma(s) - observed_skew, 1e-6, SIGMA_BOUND)
    )
    w = np.exp(sigma**2)
    exp_mu = float(np.sqrt(variance / ((w - 1.0) * w)))
    tau = mean - exp_mu * np.exp(sigma**2 / 2.0)
    return Lognormal3Fit(
        loc=tau, scale=exp_mu, shape=sigma, method="mom", sample_size=x.size
    )


def maximum_likelihood(values: Sequence[Any]) -> Lognormal3Fit:
    """Fit by MLE over ``(mu, log(sigma), tau)`` with ``tau < min(x)``."""
    x = validate_ams(values)
    start = method_of_moments(x)
    minimum = float(np.min(x))

    def negative_log_likelihood(theta: np.ndarray) -> float:
        mu, log_sigma, gap = float(theta[0]), float(theta[1]), float(theta[2])
        sigma = float(np.exp(log_sigma))
        tau = minimum - float(np.exp(gap))
        if not np.isfinite(sigma) or sigma >= SIGMA_BOUND:
            return 1e100
        value = log_likelihood(x, tau, float(np.exp(mu)), sigma)
        return -value if np.isfinite(value) else 1e100

    result = minimize(
        negative_log_likelihood,
        x0=np.array([
            np.log(start.scale),
            np.log(start.shape),
            np.log(max(minimum - start.loc, 1e-6)),
        ]),
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000, "maxfev": 4000},
    )
    if not result.success:
        raise RuntimeError(f"Log-Normal 3P MLE optimiser failed: {result.message}")
    mu, sigma = float(result.x[0]), float(np.exp(result.x[1]))
    tau = minimum - float(np.exp(result.x[2]))
    scale = float(np.exp(mu))
    validate_parameters(tau, scale)
    return Lognormal3Fit(
        loc=tau,
        scale=scale,
        shape=sigma,
        method="mle",
        sample_size=x.size,
        converged=bool(result.success),
        optimiser_message=str(result.message),
        log_likelihood=log_likelihood(x, tau, scale, sigma),
    )


def probability_weighted_moments(values: Sequence[Any]) -> Lognormal3Fit:
    """Fit by L-moments of the shifted log-normal sample."""
    x = np.sort(validate_ams(values))
    n = x.size
    j = np.arange(n, dtype=float)
    b0 = float(np.mean(x))
    b1 = float(np.mean((j / (n - 1.0)) * x))
    b2 = float(np.mean((j * (j - 1.0) / ((n - 1.0) * (n - 2.0))) * x))
    l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
    if l2 <= 0:
        raise ValueError("Log-Normal 3P PWM requires a positive L2 moment.")
    tau3 = l3 / l2
    if tau3 <= 0 or tau3 >= _tau3_from_sigma(SIGMA_BOUND):
        raise ValueError("Sample L-skewness is outside the Log-Normal 3P PWM range.")
    sigma = float(brentq(lambda s: _tau3_from_sigma(s) - tau3, 1e-4, SIGMA_BOUND))
    exp_mu = l2 / _l2_std(sigma)
    threshold = l1 - exp_mu * np.exp(sigma**2 / 2.0)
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
