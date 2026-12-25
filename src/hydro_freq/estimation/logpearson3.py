"""Log-Pearson III estimation (base-10 log space).

The three Pearson III estimators are applied to ``log10(x)``; parameters are
reported in log space (``loc = mu_log``, ``scale = sigma_log``, ``shape = gamma``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import pearson3

from hydro_freq.data import validate_ams
from hydro_freq.distributions.base import validate_parameters
from hydro_freq.estimation import pearson3 as pearson3_estimation
from hydro_freq.estimation.pearson3 import SKEW_BOUND

LOG_BASE = 10.0
LN_BASE = np.log(LOG_BASE)


@dataclass(frozen=True)
class LogPearson3Fit:
    """Result of fitting a base-10 Log-Pearson III distribution."""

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
        return "logpearson3"

    @property
    def n_parameters(self) -> int:
        return 3


def _log_sample(values: Sequence[Any]) -> np.ndarray:
    x = validate_ams(values, label="values")
    if not np.all(x > 0):
        raise ValueError("Log-Pearson III requires strictly positive observations.")
    return np.log10(x)


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """Log-Pearson III log-likelihood including the log-transform Jacobian."""
    if not np.isfinite(shape) or abs(shape) > SKEW_BOUND:
        raise ValueError("Log-Pearson III skewness must be finite and within +/-10.")
    validate_parameters(loc, scale)
    x = validate_ams(values, label="values")
    if not np.all(x > 0):
        raise ValueError("Log-Pearson III requires strictly positive observations.")
    logs = np.log10(x)
    return float(
        np.sum(pearson3.logpdf(logs, shape, loc=loc, scale=scale))
        - x.size * np.log(LN_BASE)
        - np.sum(np.log(x))
    )


def _wrap(fit: Any, values: Sequence[Any]) -> LogPearson3Fit:
    try:
        loc, scale = validate_parameters(fit.loc, fit.scale)
        gamma = float(fit.shape)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Log-Pearson III estimator returned invalid parameters: {exc}"
        ) from exc
    if not np.isfinite(gamma) or abs(gamma) > SKEW_BOUND:
        raise ValueError(
            "Log-Pearson III estimator returned non-finite or out-of-range skewness."
        )
    likelihood = log_likelihood(values, loc, scale, gamma)
    if not np.isfinite(likelihood):
        raise ValueError(
            "Log-Pearson III fit produced a non-finite log-likelihood; "
            "its support may exclude observations."
        )
    return LogPearson3Fit(
        loc=loc,
        scale=scale,
        shape=gamma,
        method=fit.method,
        sample_size=fit.sample_size,
        converged=fit.converged,
        optimiser_message=fit.optimiser_message,
        log_likelihood=likelihood,
    )


def method_of_moments(values: Sequence[Any]) -> LogPearson3Fit:
    """Fit Log-Pearson III by Pearson III MoM on log10 values."""
    logs = _log_sample(values)
    return _wrap(pearson3_estimation.method_of_moments(logs), values)


def maximum_likelihood(values: Sequence[Any]) -> LogPearson3Fit:
    """Fit Log-Pearson III by Pearson III MLE on log10 values, with Jacobian."""
    logs = _log_sample(values)
    return _wrap(pearson3_estimation.maximum_likelihood(logs), values)


def probability_weighted_moments(values: Sequence[Any]) -> LogPearson3Fit:
    """Fit Log-Pearson III by Pearson III L-moments on log10 values."""
    logs = _log_sample(values)
    return _wrap(pearson3_estimation.probability_weighted_moments(logs), values)


LOGPEARSON3_ESTIMATORS: dict[str, Callable[[Sequence[Any]], LogPearson3Fit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_logpearson3(values: Sequence[Any], method: str) -> LogPearson3Fit:
    """Dispatch to a named Log-Pearson III estimator."""
    try:
        estimator = LOGPEARSON3_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(LOGPEARSON3_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "LogPearson3Fit", "LOGPEARSON3_ESTIMATORS", "fit_logpearson3",
    "log_likelihood", "method_of_moments", "maximum_likelihood",
    "probability_weighted_moments",
]
