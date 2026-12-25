"""Gamma parameter estimation: MoM, MLE and PWM/L-moments.

Parameter mapping: ``shape = a > 0``, ``scale = theta > 0``, ``loc = 0``.
The PWM relation ``lambda2 = theta * Gamma(a+0.5) / (Gamma(a) * sqrt(pi))``
was verified against simulation before implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import gamma as scipy_gamma

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters

SHAPE_BOUNDS = (1e-3, 1e4)


@dataclass(frozen=True)
class GammaFit:
    """Result of fitting a Gamma distribution to an AMS."""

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
        return "gamma"

    @property
    def n_parameters(self) -> int:
        return 2


def _positive_sample(values: Sequence[Any]) -> np.ndarray:
    x = validate_ams(values, label="values")
    if not np.all(x > 0):
        raise ValueError("Gamma fitting requires strictly positive observations.")
    return x


def _log_likelihood_array(x: np.ndarray, shape: float, scale: float) -> float:
    return float(
        -x.size * (shape * np.log(scale) + gammaln(shape))
        + (shape - 1.0) * np.sum(np.log(x))
        - np.sum(x) / scale
    )


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """Gamma log-likelihood with the fixed-zero threshold."""
    if loc != 0.0:
        raise ValueError("Gamma threshold loc must be 0 in this implementation.")
    validate_parameters(loc, scale)
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Gamma shape must be finite and > 0.")
    x = _positive_sample(values)
    return _log_likelihood_array(x, shape, scale)


def method_of_moments(values: Sequence[Any]) -> GammaFit:
    """Fit Gamma by matching mean and variance (`ddof=0` moments)."""
    x = _positive_sample(values)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = float(np.mean(x))
        variance = float(np.mean((x - mean) ** 2))
        if variance <= 0:
            raise ValueError("Gamma MoM requires a non-constant sample.")
        shape = mean**2 / variance
        scale = variance / mean
    try:
        loc, scale = validate_parameters(0.0, scale)
    except ValueError as exc:
        raise ValueError(f"Gamma MoM produced non-finite parameters: {exc}") from exc
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Gamma MoM produced a non-finite or non-positive shape.")
    return GammaFit(
        loc=loc, scale=scale, shape=shape, method="mom", sample_size=x.size
    )


def maximum_likelihood(values: Sequence[Any]) -> GammaFit:
    """Fit Gamma by MLE over ``(log a, log theta)`` with convergence check."""
    x = _positive_sample(values)
    start = method_of_moments(x)

    def negative_log_likelihood(theta: np.ndarray) -> float:
        shape, scale = float(np.exp(theta[0])), float(np.exp(theta[1]))
        if not (np.isfinite(shape) and np.isfinite(scale)):
            return 1e100
        value = _log_likelihood_array(x, shape, scale)
        return -value if np.isfinite(value) else 1e100

    result = minimize(
        negative_log_likelihood,
        x0=np.array([np.log(start.shape), np.log(start.scale)]),
        method="L-BFGS-B",
        bounds=[(-20.0, 20.0), (-20.0, 20.0)],
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Gamma MLE optimiser failed: {result.message}")
    if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
        raise RuntimeError("Gamma MLE optimiser returned non-finite parameters.")
    shape, scale = float(np.exp(result.x[0])), float(np.exp(result.x[1]))
    if not (SHAPE_BOUNDS[0] <= shape <= SHAPE_BOUNDS[1]):
        raise RuntimeError(
            f"Gamma MLE shape {shape:.6g} is outside the stable range {SHAPE_BOUNDS}."
        )
    loc, scale = validate_parameters(0.0, scale)
    likelihood = _log_likelihood_array(x, shape, scale)
    if not np.isfinite(likelihood):
        raise RuntimeError("Gamma MLE produced a non-finite log-likelihood.")
    return GammaFit(
        loc=loc,
        scale=scale,
        shape=shape,
        method="mle",
        sample_size=x.size,
        converged=bool(result.success),
        optimiser_message=str(result.message),
        log_likelihood=likelihood,
    )


def _l2_over_l1(shape: float) -> float:
    """Theoretical lambda2/lambda1 ratio for Gamma with shape ``a``."""
    return float(np.exp(gammaln(shape + 0.5) - gammaln(shape)) / (shape * np.sqrt(np.pi)))


def probability_weighted_moments(values: Sequence[Any]) -> GammaFit:
    """Fit Gamma from L1 and L2 using the verified Gamma L-scale relation."""
    x = np.sort(_positive_sample(values))
    n = x.size
    j = np.arange(n, dtype=float)
    b0 = float(np.mean(x))
    b1 = float(np.mean((j / (n - 1.0)) * x))
    l1, l2 = b0, 2.0 * b1 - b0
    if l1 <= 0 or l2 <= 0:
        raise ValueError("Gamma PWM requires positive L1 and L2 moments.")
    ratio = l2 / l1
    from scipy.optimize import brentq

    lo, hi = SHAPE_BOUNDS
    r_lo, r_hi = _l2_over_l1(lo), _l2_over_l1(hi)
    if not r_hi <= ratio <= r_lo:  # ratio decreases with a
        raise ValueError(
            f"Sample L2/L1 {ratio:.4g} is outside the Gamma PWM range "
            f"[{r_hi:.4g}, {r_lo:.4g}]."
        )
    shape = float(brentq(lambda a: _l2_over_l1(a) - ratio, lo, hi))
    scale = l1 / shape
    try:
        loc, scale = validate_parameters(0.0, scale)
    except ValueError as exc:
        raise ValueError(f"Gamma PWM produced non-finite parameters: {exc}") from exc
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Gamma PWM produced a non-finite or non-positive shape.")
    return GammaFit(loc=loc, scale=scale, shape=shape, method="pwm", sample_size=n)


GAMMA_ESTIMATORS: dict[str, Callable[[Sequence[Any]], GammaFit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_gamma(values: Sequence[Any], method: str) -> GammaFit:
    """Dispatch to a named Gamma estimator."""
    try:
        estimator = GAMMA_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(GAMMA_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "GammaFit",
    "GAMMA_ESTIMATORS",
    "fit_gamma",
    "log_likelihood",
    "method_of_moments",
    "maximum_likelihood",
    "probability_weighted_moments",
]
