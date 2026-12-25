"""Gumbel parameter estimation: MoM, MLE, and PWM/L-moments.

Each estimator returns the same :class:`GumbelFit` structure.  ``loc`` and
``scale`` follow ``scipy.stats.gumbel_r`` conventions (HYFRAN may label them
``u`` and ``alpha``).  The named estimators never silently substitute one
another, and intermediate values are not rounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from hydro_freq.data import validate_ams
from hydro_freq.constants import EULER_GAMMA
from hydro_freq.distributions.base import validate_parameters

LN2 = np.log(2.0)


@dataclass(frozen=True)
class GumbelFit:
    """Result of fitting a Gumbel distribution to an AMS.

    Attributes
    ----------
    loc, scale:
        Estimated Gumbel parameters; ``scale`` is strictly positive.
    method:
        One of ``"mom"``, ``"mle"``, ``"pwm"``.
    sample_size:
        Number of observations used for the fit.
    converged:
        Optimiser convergence for MLE; ``None`` for closed-form estimators.
    optimiser_message:
        Optimiser status message for MLE; otherwise ``None``.
    log_likelihood:
        Maximised log-likelihood for MLE only; ``None`` for other estimators.
        For non-MLE estimates use :func:`log_likelihood` and label the result
        ``log_likelihood_at_estimate``.
    """

    loc: float
    scale: float
    method: str
    sample_size: int
    converged: bool | None = None
    optimiser_message: str | None = None
    log_likelihood: float | None = None

    @property
    def family(self) -> str:
        return "gumbel"

    @property
    def shape(self) -> float:
        return 0.0

    @property
    def n_parameters(self) -> int:
        return 2


def _log_likelihood_array(x: np.ndarray, loc: float, scale: float) -> float:
    """Log-likelihood for an already validated 1-D sample."""
    z = (x - loc) / scale
    return float(-x.size * np.log(scale) - np.sum(z) - np.sum(np.exp(-z)))


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float
) -> float:
    """Gumbel log-likelihood of a validated sample at given parameters.

    This is a neutral function: for MLE it reports the maximised likelihood,
    while for MoM/PWM it must be labelled ``log_likelihood_at_estimate`` and
    must not be described as maximised.
    """
    x = validate_ams(values, label="values")
    loc, scale = validate_parameters(loc, scale)
    return _log_likelihood_array(x, loc, scale)


def method_of_moments(values: Sequence[Any]) -> GumbelFit:
    """Fit Gumbel by the method of moments using the sample std with ``ddof=1``.

    ``scale = s * sqrt(6) / pi`` and ``loc = mean - gamma * scale``.  The
    ``ddof=1`` convention is mandatory for this named estimator; population
    moments (``ddof=0``) are a different convention and are not used here.
    """
    x = validate_ams(values)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(x))
        s = float(np.std(x, ddof=1))
        scale = s * np.sqrt(6.0) / np.pi
    if not scale > 0:
        raise ValueError(
            "Method of moments produced a non-positive scale; constant samples "
            "cannot be fitted with this estimator."
        )
    loc = mean - EULER_GAMMA * scale
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(f"Gumbel MoM produced non-finite parameters: {exc}") from exc
    return GumbelFit(loc=loc, scale=scale, method="mom", sample_size=x.size)


def maximum_likelihood(values: Sequence[Any]) -> GumbelFit:
    """Fit Gumbel by maximum likelihood over ``(loc, log(scale))``.

    The negative log-likelihood is minimised with BFGS using its analytic
    gradient.  ``scale = exp(log_scale)`` keeps the parameter strictly
    positive.  Optimiser failure raises an error; it never falls back to a
    different estimator.  Starting values come from the method of moments.
    """
    x = validate_ams(values)
    start = method_of_moments(x)

    def negative_log_likelihood(theta: np.ndarray) -> tuple[float, np.ndarray]:
        loc, log_scale = float(theta[0]), float(theta[1])
        scale = np.exp(log_scale)
        z = (x - loc) / scale
        exp_neg_z = np.exp(-z)
        nll = x.size * log_scale + np.sum(z) + np.sum(exp_neg_z)
        # z = (x - loc) / scale; d/dlog_scale(z) = -z.
        grad_loc = (np.sum(exp_neg_z) - x.size) / scale
        grad_log_scale = x.size + np.sum(z * (exp_neg_z - 1.0))
        return float(nll), np.array([grad_loc, grad_log_scale])

    result = minimize(
        negative_log_likelihood,
        x0=np.array([start.loc, np.log(start.scale)]),
        jac=True,
        method="BFGS",
        # Tolerances below ~1e-6 trigger precision-loss termination on some
        # samples without materially improving the parameters.
        options={"gtol": 1e-6, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"MLE optimiser failed: {result.message}")
    if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
        raise RuntimeError("MLE optimiser returned non-finite parameters.")

    loc = float(result.x[0])
    scale = float(np.exp(result.x[1]))
    validate_parameters(loc, scale)
    likelihood = _log_likelihood_array(x, loc, scale)
    if not np.isfinite(likelihood):
        raise RuntimeError("MLE produced a non-finite log-likelihood.")
    return GumbelFit(
        loc=loc,
        scale=scale,
        method="mle",
        sample_size=x.size,
        converged=bool(result.success),
        optimiser_message=str(result.message),
        log_likelihood=likelihood,
    )


def probability_weighted_moments(values: Sequence[Any]) -> GumbelFit:
    """Fit Gumbel by PWM / first two L-moments.

    For ascending order statistics and zero-based index ``j``:
    ``b0 = mean(x)``, ``b1 = mean((j / (n - 1)) * x_sorted[j])``,
    ``scale = (2 * b1 - b0) / ln(2)``, ``loc = b0 - gamma * scale``.
    """
    x = validate_ams(values)
    x_sorted = np.sort(x)
    j = np.arange(x.size, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        b0 = float(np.mean(x_sorted))
        b1 = float(np.mean((j / (x.size - 1)) * x_sorted))
        scale = (2.0 * b1 - b0) / LN2
    if not scale > 0 or not np.isfinite(scale):
        raise ValueError(
            "PWM produced a non-positive or non-finite scale; check the sample."
        )
    loc = b0 - EULER_GAMMA * scale
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(f"Gumbel PWM produced non-finite parameters: {exc}") from exc
    return GumbelFit(loc=loc, scale=scale, method="pwm", sample_size=x.size)


ESTIMATORS: dict[str, Callable[[Sequence[Any]], GumbelFit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_gumbel(values: Sequence[Any], method: str) -> GumbelFit:
    """Dispatch to a named estimator; unknown names raise ``ValueError``."""
    try:
        estimator = ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "EULER_GAMMA",
    "GumbelFit",
    "ESTIMATORS",
    "fit_gumbel",
    "log_likelihood",
    "maximum_likelihood",
    "method_of_moments",
    "probability_weighted_moments",
]
