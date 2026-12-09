"""GEV parameter estimation: MoM, MLE, and PWM/L-moments.

Uses the GEV maximum-value convention
``F(x) = exp(-(1 + xi*(x-loc)/scale)**(-1/xi))`` with ``xi = 0`` reducing to
Gumbel.  SciPy's ``genextreme`` shape is ``c = -xi``.  The moment and
L-moment relations used below were verified against SciPy and simulation:

* ``lambda1 = loc + scale * (Gamma(1-xi) - 1) / xi``
* ``lambda2 = scale * Gamma(1-xi) * (2**xi - 1) / xi``
* ``tau3 = (2*3**xi - 3*2**xi + 1) / (2**xi - 1)``
* population skewness ``= sign(xi) * (Gamma(1-3xi) - 3 Gamma(1-xi)Gamma(1-2xi)
  + 2 Gamma(1-xi)^3) / (Gamma(1-2xi) - Gamma(1-xi)^2)**1.5``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammaln
from scipy.stats import skew as sample_skew

from hydro_freq.data import validate_ams
from hydro_freq.constants import EULER_GAMMA
from hydro_freq.distributions.base import validate_parameters
from hydro_freq.distributions.gev import validate_shape

ZERO_TOLERANCE = 1e-10
SHAPE_BOUNDS = (-0.9, 2.0)
# Population skewness needs Gamma(1-3*xi), so xi must stay below 1/3.
MOM_SHAPE_BOUNDS = (-0.9, 0.32)
GUMBEL_SKEW = 12.0 * np.sqrt(6.0) / np.pi**2


@dataclass(frozen=True)
class GEVFit:
    """Result of fitting a GEV distribution to an AMS."""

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
        return "gev"

    @property
    def n_parameters(self) -> int:
        return 3


def _gamma(a: float) -> float:
    return float(np.exp(gammaln(a)))


def _l_skewness(xi: float) -> float:
    """Theoretical L-skewness tau3 of GEV with shape xi (xi=0 by limit)."""
    if abs(xi) < ZERO_TOLERANCE:
        return float((2.0 * np.log(3.0) - 3.0 * np.log(2.0)) / np.log(2.0))
    return float(
        (2.0 * 3.0**xi - 3.0 * 2.0**xi + 1.0) / (2.0**xi - 1.0)
    )


def _population_skewness(xi: float) -> float:
    """Theoretical Pearson skewness of GEV with shape xi."""
    if abs(xi) < ZERO_TOLERANCE:
        return GUMBEL_SKEW
    g1 = _gamma(1.0 - xi)
    g2 = _gamma(1.0 - 2.0 * xi)
    g3 = _gamma(1.0 - 3.0 * xi)
    variance = g2 - g1**2
    if variance <= 0:
        raise ValueError("GEV moment variance is non-positive for this shape.")
    return float(
        np.sign(xi) * (g3 - 3.0 * g1 * g2 + 2.0 * g1**3) / variance**1.5
    )


def _log_likelihood_array(x: np.ndarray, loc: float, scale: float, xi: float) -> float:
    """Log-likelihood for an already validated sample (xi=0 handled explicitly)."""
    if abs(xi) < ZERO_TOLERANCE:
        z = (x - loc) / scale
        return float(-x.size * np.log(scale) - np.sum(z) - np.sum(np.exp(-z)))
    t = 1.0 + xi * (x - loc) / scale
    if not np.all(t > 0):
        return -np.inf
    return float(
        -x.size * np.log(scale)
        - (1.0 + 1.0 / xi) * np.sum(np.log(t))
        - np.sum(t ** (-1.0 / xi))
    )


def log_likelihood(
    values: Sequence[Any], loc: float, scale: float, shape: float
) -> float:
    """GEV log-likelihood of a validated sample at the given parameters."""
    x = validate_ams(values, label="values")
    loc, scale = validate_parameters(loc, scale)
    xi = validate_shape(shape)
    return _log_likelihood_array(x, loc, scale, xi)


def method_of_moments(values: Sequence[Any]) -> GEVFit:
    """Fit GEV by matching mean, variance and skewness (`ddof=0` moments).

    The shape is found by bracketed root-finding on the theoretical skewness;
    the Gumbel limit (xi = 0) is handled explicitly.  The moment convention is
    documented here because `ddof=1` is used only by the Gumbel MoM estimator.
    """
    x = validate_ams(values)
    mean = float(np.mean(x))
    variance = float(np.mean((x - mean) ** 2))
    if variance <= 0:
        raise ValueError("Method of moments requires a non-constant sample.")
    observed_skew = float(sample_skew(x, bias=True))

    low, high = MOM_SHAPE_BOUNDS
    f_low = _population_skewness(low) - observed_skew
    f_high = _population_skewness(high) - observed_skew
    if f_low * f_high > 0:
        raise ValueError(
            f"Sample skewness {observed_skew:.4g} is outside the GEV moment "
            f"range [{_population_skewness(low):.4g}, "
            f"{_population_skewness(high):.4g}]."
        )
    xi = float(brentq(lambda s: _population_skewness(s) - observed_skew, low, high))

    g1 = _gamma(1.0 - xi)
    if abs(xi) < ZERO_TOLERANCE:
        scale = np.sqrt(variance) * np.sqrt(6.0) / np.pi
        loc = mean - EULER_GAMMA * scale
    else:
        v = _gamma(1.0 - 2.0 * xi) - g1**2
        scale = float(np.sqrt(variance * xi**2 / v))
        loc = mean - scale * (g1 - 1.0) / xi
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("GEV method of moments produced a non-positive scale.")
    return GEVFit(loc=loc, scale=scale, shape=xi, method="mom", sample_size=x.size)


def maximum_likelihood(values: Sequence[Any]) -> GEVFit:
    """Fit GEV by maximum likelihood over ``(loc, log(scale), shape)``.

    Nelder-Mead is used because the feasibility constraint
    ``1 + xi*(x-loc)/scale > 0`` makes gradient-based optimisers fragile near
    the boundary.  Infeasible points receive a large finite penalty.  The
    shape is bounded to (-0.9, 2.0); optimiser failure raises rather than
    falling back to a different estimator.  Starting values come from PWM.
    """
    x = validate_ams(values)
    start = probability_weighted_moments(x)

    def negative_log_likelihood(theta: np.ndarray) -> float:
        loc, log_scale, xi = float(theta[0]), float(theta[1]), float(theta[2])
        if xi <= SHAPE_BOUNDS[0] or xi >= SHAPE_BOUNDS[1]:
            return 1e100
        scale = np.exp(log_scale)
        value = _log_likelihood_array(x, loc, scale, xi)
        if not np.isfinite(value):
            return 1e100
        return -value

    initial = np.array([start.loc, np.log(start.scale), start.shape])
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
        raise RuntimeError(f"GEV MLE optimiser failed: {result.message}")

    loc = float(result.x[0])
    scale = float(np.exp(result.x[1]))
    xi = float(result.x[2])
    validate_parameters(loc, scale)
    validate_shape(xi)
    return GEVFit(
        loc=loc,
        scale=scale,
        shape=xi,
        method="mle",
        sample_size=x.size,
        converged=bool(result.success),
        optimiser_message=str(result.message),
        log_likelihood=_log_likelihood_array(x, loc, scale, xi),
    )


def probability_weighted_moments(values: Sequence[Any]) -> GEVFit:
    """Fit GEV by the first three L-moments (PWM estimators).

    ``b0 = mean(x)``, ``b1 = mean(j/(n-1) * x_sorted[j])``,
    ``b2 = mean(j(j-1)/((n-1)(n-2)) * x_sorted[j])`` with zero-based ``j``;
    ``L1 = b0``, ``L2 = 2b1-b0``, ``L3 = 6b2-6b1+b0``.  The shape is solved
    from ``tau3 = L3/L2`` and the scale/location from ``L1, L2``.
    """
    x = validate_ams(values)
    x_sorted = np.sort(x)
    n = x.size
    j = np.arange(n, dtype=float)
    b0 = float(np.mean(x_sorted))
    b1 = float(np.mean((j / (n - 1.0)) * x_sorted))
    b2 = float(np.mean((j * (j - 1.0) / ((n - 1.0) * (n - 2.0))) * x_sorted))
    l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
    if l2 <= 0:
        raise ValueError("GEV PWM requires a positive L2 scale moment.")

    tau3 = l3 / l2
    low, high = SHAPE_BOUNDS
    if not (_l_skewness(low) <= tau3 <= _l_skewness(high)):
        raise ValueError(
            f"Sample L-skewness {tau3:.4g} is outside the GEV PWM range "
            f"[{_l_skewness(low):.4g}, {_l_skewness(high):.4g}]."
        )
    xi = float(brentq(lambda s: _l_skewness(s) - tau3, low, high))

    g1 = _gamma(1.0 - xi)
    if abs(xi) < ZERO_TOLERANCE:
        scale = l2 / np.log(2.0)
        loc = l1 - EULER_GAMMA * scale
    else:
        scale = float(l2 * xi / (g1 * (2.0**xi - 1.0)))
        loc = l1 - scale * (g1 - 1.0) / xi
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("GEV PWM produced a non-positive or non-finite scale.")
    return GEVFit(loc=loc, scale=scale, shape=xi, method="pwm", sample_size=n)


GEV_ESTIMATORS: dict[str, Callable[[Sequence[Any]], GEVFit]] = {
    "mom": method_of_moments,
    "mle": maximum_likelihood,
    "pwm": probability_weighted_moments,
}


def fit_gev(values: Sequence[Any], method: str) -> GEVFit:
    """Dispatch to a named GEV estimator; unknown names raise ``ValueError``."""
    try:
        estimator = GEV_ESTIMATORS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown estimator {method!r}; choose from {sorted(GEV_ESTIMATORS)}."
        ) from exc
    return estimator(values)


__all__ = [
    "GEVFit",
    "GEV_ESTIMATORS",
    "fit_gev",
    "log_likelihood",
    "maximum_likelihood",
    "method_of_moments",
    "probability_weighted_moments",
]
