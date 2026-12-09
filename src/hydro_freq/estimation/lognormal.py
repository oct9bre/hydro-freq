"""Log-Normal parameter estimation in log-space.

The three estimators are the Normal estimators applied to ``log(x)``:
``loc = 0`` (threshold), ``scale = exp(mu)``, ``shape = s`` (log-space sd).
Non-positive observations are rejected explicitly — they cannot be logged and
are never silently removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import lognorm

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters


@dataclass(frozen=True)
class LognormalFit:
    """Result of fitting a Log-Normal distribution to an AMS."""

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
        return "lognormal"

    @property
    def n_parameters(self) -> int:
        return 2


def _log_sample(values: Sequence[Any]) -> np.ndarray:
    x = validate_ams(values, label="values")
    if not np.all(x > 0):
        raise ValueError("Log-Normal fitting requires strictly positive observations.")
    return np.log(x)


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """Log-Normal log-likelihood with the fixed-zero threshold."""
    if loc != 0.0:
        raise ValueError("Log-Normal threshold loc must be 0 in this implementation.")
    validate_parameters(loc, scale)
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Log-Normal shape must be finite and > 0.")
    x = validate_ams(values, label="values")
    if not np.all(x > 0):
        raise ValueError("Log-Normal fitting requires strictly positive observations.")
    return float(np.sum(lognorm.logpdf(x, shape, loc=0.0, scale=scale)))


def method_of_moments(values: Sequence[Any]) -> LognormalFit:
    """Fit Log-Normal by matching log-space mean and ``ddof=1`` standard deviation."""
    logs = _log_sample(values)
    scale = float(np.std(logs, ddof=1))
    if scale <= 0:
        raise ValueError("Log-Normal MoM requires a non-constant sample.")
    mu = float(np.mean(logs))
    return LognormalFit(
        loc=0.0, scale=float(np.exp(mu)), shape=scale,
        method="mom", sample_size=logs.size,
    )


def maximum_likelihood(values: Sequence[Any]) -> LognormalFit:
    """Closed-form Log-Normal MLE (log-space ``ddof=0``), matching SciPy with floc=0."""
    logs = _log_sample(values)
    shape = float(np.std(logs, ddof=0))
    if shape <= 0:
        raise ValueError("Log-Normal MLE requires a non-constant sample.")
    loc, scale = 0.0, float(np.exp(np.mean(logs)))
    return LognormalFit(
        loc=loc,
        scale=scale,
        shape=shape,
        method="mle",
        sample_size=logs.size,
        converged=True,
        optimiser_message="closed-form MLE in log space",
        log_likelihood=log_likelihood(values, loc, scale, shape),
    )


def probability_weighted_moments(values: Sequence[Any]) -> LognormalFit:
    """Fit Log-Normal by L-moments of the log-transformed sample."""
    logs = np.sort(_log_sample(values))
    n = logs.size
    j = np.arange(n, dtype=float)
    b0 = float(np.mean(logs))
    b1 = float(np.mean((j / (n - 1.0)) * logs))
    l2 = 2.0 * b1 - b0
    shape = l2 * np.sqrt(np.pi)
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Log-Normal PWM produced a non-positive shape.")
    return LognormalFit(
        loc=0.0, scale=float(np.exp(b0)), shape=shape, method="pwm", sample_size=n
    )


LOGNORMAL_ESTIMATORS: dict[str, Callable[[Sequence[Any]], LognormalFit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_lognormal(values: Sequence[Any], method: str) -> LognormalFit:
    """Dispatch to a named Log-Normal estimator."""
    try:
        estimator = LOGNORMAL_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(LOGNORMAL_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "LognormalFit",
    "LOGNORMAL_ESTIMATORS",
    "fit_lognormal",
    "log_likelihood",
    "method_of_moments",
    "maximum_likelihood",
    "probability_weighted_moments",
]
