"""Normal parameter estimation: MoM, MLE and PWM/L-moments.

Conventions are explicit: MoM uses the sample standard deviation with
``ddof=1``, MLE uses the population divisor (``ddof=0``) and matches
``scipy.stats.norm.fit``, and PWM uses ``lambda2 = sigma / sqrt(pi)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import norm

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters


@dataclass(frozen=True)
class NormalFit:
    """Result of fitting a Normal distribution to an AMS."""

    loc: float
    scale: float
    method: str
    sample_size: int
    converged: bool | None = None
    optimiser_message: str | None = None
    log_likelihood: float | None = None

    @property
    def family(self) -> str:
        return "normal"

    @property
    def shape(self) -> float:
        return 0.0

    @property
    def n_parameters(self) -> int:
        return 2


def log_likelihood(values: Sequence[Any], loc: float, scale: float) -> float:
    """Normal log-likelihood of a validated sample."""
    x = validate_ams(values, label="values")
    loc, scale = validate_parameters(loc, scale)
    return float(np.sum(norm.logpdf(x, loc=loc, scale=scale)))


def method_of_moments(values: Sequence[Any]) -> NormalFit:
    """Fit Normal by matching the mean and ``ddof=1`` standard deviation."""
    x = validate_ams(values)
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.std(x, ddof=1))
        loc = float(np.mean(x))
    if scale <= 0:
        raise ValueError("Normal MoM requires a non-constant sample.")
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(f"Normal MoM produced non-finite parameters: {exc}") from exc
    return NormalFit(loc=loc, scale=scale, method="mom", sample_size=x.size)


def maximum_likelihood(values: Sequence[Any]) -> NormalFit:
    """Closed-form Normal MLE (``ddof=0``), matching ``scipy.stats.norm.fit``."""
    x = validate_ams(values)
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.std(x, ddof=0))
        loc = float(np.mean(x))
    if scale <= 0:
        raise ValueError("Normal MLE requires a non-constant sample.")
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(f"Normal MLE produced non-finite parameters: {exc}") from exc
    likelihood = log_likelihood(x, loc, scale)
    if not np.isfinite(likelihood):
        raise ValueError("Normal MLE produced a non-finite log-likelihood.")
    return NormalFit(
        loc=loc,
        scale=scale,
        method="mle",
        sample_size=x.size,
        converged=True,
        optimiser_message="closed-form MLE",
        log_likelihood=likelihood,
    )


def probability_weighted_moments(values: Sequence[Any]) -> NormalFit:
    """Fit Normal by L-moments: ``L1 = mean`` and ``L2 = sigma / sqrt(pi)``."""
    x = validate_ams(values)
    x_sorted = np.sort(x)
    n = x.size
    j = np.arange(n, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        b0 = float(np.mean(x_sorted))
        b1 = float(np.mean((j / (n - 1.0)) * x_sorted))
        l2 = 2.0 * b1 - b0
        scale = l2 * np.sqrt(np.pi)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Normal PWM produced a non-positive scale.")
    try:
        b0, scale = validate_parameters(b0, scale)
    except ValueError as exc:
        raise ValueError(f"Normal PWM produced non-finite parameters: {exc}") from exc
    return NormalFit(loc=b0, scale=scale, method="pwm", sample_size=n)


NORMAL_ESTIMATORS: dict[str, Callable[[Sequence[Any]], NormalFit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_normal(values: Sequence[Any], method: str) -> NormalFit:
    """Dispatch to a named Normal estimator."""
    try:
        estimator = NORMAL_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(NORMAL_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "NormalFit",
    "NORMAL_ESTIMATORS",
    "fit_normal",
    "log_likelihood",
    "method_of_moments",
    "maximum_likelihood",
    "probability_weighted_moments",
]
