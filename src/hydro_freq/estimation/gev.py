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
from scipy.special import gamma, zeta
from scipy.stats import skew as sample_skew

from hydro_freq.data import validate_ams
from hydro_freq.constants import EULER_GAMMA
from hydro_freq.distributions.base import validate_parameters
from hydro_freq.distributions.gev import validate_shape

ZERO_TOLERANCE = 1e-10
SHAPE_BOUNDS = (-0.9, 2.0)
# L-moments/PWM require a finite mean and positive Gamma(1-xi), so xi < 1.
PWM_SHAPE_BOUNDS = (-0.9, 1.0)
# Population skewness needs Gamma(1-3*xi), so xi must stay below 1/3.
MOM_SHAPE_BOUNDS = (-0.9, 0.32)
GUMBEL_SKEW = 12.0 * np.sqrt(6.0) * zeta(3.0) / np.pi**3
_SKEW_SERIES_TERMS = 30
_SKEW_SERIES_COEFFS = tuple(
    (
        zeta(n) * (2.0**n - 2.0) / n,
        zeta(n) * (3.0**n - 3.0 * 2.0**n + 3.0) / n,
    )
    for n in range(2, _SKEW_SERIES_TERMS + 1)
)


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
    """Gamma function, preserving its sign for negative arguments."""
    return float(gamma(a))


def _l_skewness(xi: float) -> float:
    """Theoretical L-skewness tau3 of GEV with shape xi (xi=0 by limit)."""
    if abs(xi) < ZERO_TOLERANCE:
        return float((2.0 * np.log(3.0) - 3.0 * np.log(2.0)) / np.log(2.0))
    return float(
        (2.0 * 3.0**xi - 3.0 * 2.0**xi + 1.0) / (2.0**xi - 1.0)
    )


def _population_skewness(xi: float) -> float:
    """Theoretical Pearson skewness of GEV with shape xi.

    Near the Gumbel limit the Gamma-function formula suffers catastrophic
    cancellation.  There we evaluate the same ratio from its log-Gamma series
    instead, which is accurate all the way to ``xi = 0``.
    """
    if abs(xi) < 0.05:
        if xi == 0.0:
            return float(GUMBEL_SKEW)
        a = 0.0
        c = 0.0
        power = xi * xi
        for a_coefficient, c_coefficient in _SKEW_SERIES_COEFFS:
            a += a_coefficient * power
            c += c_coefficient * power
            power *= xi
        b = 3.0 * a + c
        # exp(b) - 3*exp(a) + 2 = c + sum_{m>=2} (b**m - 3*a**m) / m!
        # Evaluating that sum directly avoids cancelling nearly equal terms.
        numerator = c
        a_power = a * a
        b_power = b * b
        factorial = 2.0
        for order in range(2, 16):
            numerator += (b_power - 3.0 * a_power) / factorial
            a_power *= a
            b_power *= b
            factorial *= order + 1
        denominator = np.expm1(a)
        if denominator <= 0.0:
            raise ValueError("GEV moment variance is non-positive for this shape.")
        return float(np.sign(xi) * numerator / denominator**1.5)
    if xi < 1.0 / 3.0:
        g1 = _gamma(1.0 - xi)
        g2 = _gamma(1.0 - 2.0 * xi)
        g3 = _gamma(1.0 - 3.0 * xi)
        variance = g2 - g1**2
        if variance <= 0.0:
            raise ValueError("GEV moment variance is non-positive for this shape.")
        return float(
            np.sign(xi) * (g3 - 3.0 * g1 * g2 + 2.0 * g1**3) / variance**1.5
        )
    raise ValueError("GEV moment skewness requires shape xi < 1/3.")


def _support_contains_sample(
    x: np.ndarray, loc: float, scale: float, xi: float
) -> bool:
    """Whether every observation lies strictly inside the GEV support."""
    if abs(xi) < ZERO_TOLERANCE:
        return True
    return bool(np.all(1.0 + xi * (x - loc) / scale > 0.0))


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
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = float(np.mean(x))
        variance = float(np.mean((x - mean) ** 2))
        observed_skew = float(sample_skew(x, bias=True))
    if not (np.isfinite(mean) and np.isfinite(variance)):
        raise ValueError("GEV method of moments produced non-finite moments.")
    if variance <= 0:
        raise ValueError("Method of moments requires a non-constant sample.")
    if not np.isfinite(observed_skew):
        raise ValueError("GEV method of moments produced a non-finite skewness.")

    low, high = MOM_SHAPE_BOUNDS
    f_low = _population_skewness(low) - observed_skew
    f_high = _population_skewness(high) - observed_skew
    if not (np.isfinite(f_low) and np.isfinite(f_high)):
        raise ValueError("GEV moment skewness is non-finite on the shape bounds.")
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
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(
            f"GEV method of moments produced non-finite parameters: {exc}"
        ) from exc
    if not np.isfinite(xi):
        raise ValueError("GEV method of moments produced a non-finite shape.")
    if not _support_contains_sample(x, loc, scale, xi):
        raise ValueError(
            "GEV method of moments produced a degenerate or support-violating fit."
        )
    return GEVFit(loc=loc, scale=scale, shape=xi, method="mom", sample_size=x.size)


_FALLBACK_SHAPES = (-0.25, -0.1, 0.0, 0.1, 0.25)


def _fallback_mle_starts(x: np.ndarray) -> list[GEVFit]:
    """Deterministic feasible starts used when PWM cannot start the MLE."""
    starts: list[GEVFit] = []
    try:
        mom = method_of_moments(x)
    except (ValueError, TypeError, RuntimeError, ArithmeticError):
        mom = None
    if mom is not None:
        starts.append(mom)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        spread = float(np.std(x, ddof=1))
    if not np.isfinite(spread) or spread <= 0.0:
        return starts
    minimum, maximum = float(np.min(x)), float(np.max(x))
    mean = float(np.mean(x))
    for xi in _FALLBACK_SHAPES:
        scale = spread
        if xi > 0.0:
            loc = minimum - scale
        elif xi < 0.0:
            loc = maximum + scale
        else:
            loc = mean - EULER_GAMMA * scale
        if not (np.isfinite(loc) and np.isfinite(scale) and scale > 0.0):
            continue
        if not _support_contains_sample(x, loc, scale, xi):
            continue
        starts.append(
            GEVFit(
                loc=loc,
                scale=scale,
                shape=xi,
                method="mle",
                sample_size=x.size,
            )
        )
    return starts


def _maximise_from_start(x: np.ndarray, start: GEVFit) -> GEVFit:
    """Run Nelder-Mead from one feasible start and validate the result."""

    def negative_log_likelihood(theta: np.ndarray) -> float:
        try:
            loc = float(theta[0])
            log_scale = float(theta[1])
            xi = float(theta[2])
            if not (np.isfinite(loc) and np.isfinite(log_scale) and np.isfinite(xi)):
                return 1e100
            if xi <= SHAPE_BOUNDS[0] or xi >= SHAPE_BOUNDS[1]:
                return 1e100
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scale = float(np.exp(log_scale))
                if not np.isfinite(scale) or scale <= 0.0:
                    return 1e100
                value = _log_likelihood_array(x, loc, scale, xi)
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            return 1e100
        return -value if np.isfinite(value) else 1e100

    initial = np.array([start.loc, np.log(start.scale), start.shape])
    if not np.all(np.isfinite(initial)):
        raise RuntimeError("GEV MLE start contains non-finite values.")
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
    if (
        not np.all(np.isfinite(result.x))
        or not np.isfinite(result.fun)
        or result.fun >= 1e90
    ):
        raise RuntimeError(
            "GEV MLE did not find a finite feasible solution within the shape bounds."
        )

    loc = float(result.x[0])
    scale = float(np.exp(result.x[1]))
    xi = float(result.x[2])
    loc, scale = validate_parameters(loc, scale)
    validate_shape(xi)
    shape_margin = 1e-6
    if not (
        SHAPE_BOUNDS[0] + shape_margin < xi < SHAPE_BOUNDS[1] - shape_margin
    ):
        raise RuntimeError(
            f"GEV MLE stopped at the shape bound xi={xi:.6g} "
            f"(allowed open interval {SHAPE_BOUNDS})."
        )
    if not _support_contains_sample(x, loc, scale, xi):
        raise RuntimeError(
            "GEV MLE produced parameters whose support excludes sample observations."
        )
    # A scale many orders below the sample spread is a numerical collapse
    # onto a support edge, not a usable maximum-likelihood estimate.
    spread = float(np.ptp(x))
    scale_floor = max(
        np.finfo(float).eps * max(1.0, abs(loc)), 1e-8 * spread
    )
    if scale <= scale_floor:
        raise RuntimeError(
            "GEV MLE collapsed to a degenerate scale relative to the sample."
        )
    loglik = _log_likelihood_array(x, loc, scale, xi)
    if not np.isfinite(loglik):
        raise RuntimeError("GEV MLE produced a non-finite log-likelihood.")
    return GEVFit(
        loc=loc,
        scale=scale,
        shape=xi,
        method="mle",
        sample_size=x.size,
        converged=bool(result.success),
        optimiser_message=str(result.message),
        log_likelihood=loglik,
    )


def maximum_likelihood(values: Sequence[Any]) -> GEVFit:
    """Fit GEV by maximum likelihood over ``(loc, log(scale), shape)``.

    Nelder-Mead is used because the feasibility constraint
    ``1 + xi*(x-loc)/scale > 0`` makes gradient-based optimisers fragile near
    the boundary.  Infeasible points receive a large finite penalty.  The
    shape is bounded to (-0.9, 2.0); optimiser failure raises rather than
    falling back to a different estimator.  The primary starting value comes
    from PWM; if PWM is unavailable or its optimiser run fails, deterministic
    feasible fallback starts are tried and the best valid result is returned.
    """
    x = validate_ams(values)
    pwm_failure: Exception | None = None
    pwm_start: GEVFit | None = None
    try:
        pwm_start = probability_weighted_moments(x)
    except (ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
        pwm_failure = exc

    errors: list[str] = []
    if pwm_start is not None:
        try:
            return _maximise_from_start(x, pwm_start)
        except (RuntimeError, ValueError) as exc:
            errors.append(f"PWM start: {exc}")
            fallback_starts = _fallback_mle_starts(x)
    else:
        fallback_starts = _fallback_mle_starts(x)

    best: GEVFit | None = None
    for start in fallback_starts:
        try:
            candidate = _maximise_from_start(x, start)
        except (RuntimeError, ValueError) as exc:
            errors.append(f"fallback start: {exc}")
            continue
        if best is None or (candidate.log_likelihood or -np.inf) > (
            best.log_likelihood or -np.inf
        ):
            best = candidate
    if best is not None:
        return best
    detail = "; ".join(dict.fromkeys(errors)) or "no feasible starting point"
    if pwm_failure is not None:
        detail = f"PWM failed ({pwm_failure}); {detail}"
    raise RuntimeError(f"GEV MLE failed: {detail}")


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
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b0 = float(np.mean(x_sorted))
        b1 = float(np.mean((j / (n - 1.0)) * x_sorted))
        b2 = float(np.mean((j * (j - 1.0) / ((n - 1.0) * (n - 2.0))) * x_sorted))
        l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
        if not (np.isfinite(l1) and np.isfinite(l2) and np.isfinite(l3)):
            raise ValueError("GEV PWM produced non-finite L-moments.")
        if l2 <= 0:
            raise ValueError("GEV PWM requires a positive L2 scale moment.")
        tau3 = l3 / l2
    if not np.isfinite(tau3):
        raise ValueError("GEV PWM produced a non-finite L-skewness.")
    low, high = PWM_SHAPE_BOUNDS
    if not (_l_skewness(low) <= tau3 <= _l_skewness(high)):
        raise ValueError(
            f"Sample L-skewness {tau3:.4g} is outside the GEV PWM range "
            f"[{_l_skewness(low):.4g}, {_l_skewness(high):.4g}]; "
            "L-moments require xi < 1."
        )
    xi = float(brentq(lambda s: _l_skewness(s) - tau3, low, high))

    g1 = _gamma(1.0 - xi)
    if abs(xi) < ZERO_TOLERANCE:
        scale = l2 / np.log(2.0)
        loc = l1 - EULER_GAMMA * scale
    else:
        scale = float(l2 * xi / (g1 * (2.0**xi - 1.0)))
        loc = l1 - scale * (g1 - 1.0) / xi
    try:
        loc, scale = validate_parameters(loc, scale)
    except ValueError as exc:
        raise ValueError(f"GEV PWM produced non-finite parameters: {exc}") from exc
    if not np.isfinite(xi):
        raise ValueError("GEV PWM produced a non-finite shape.")
    if not _support_contains_sample(x, loc, scale, xi):
        raise ValueError(
            "GEV PWM produced a degenerate or support-violating fit."
        )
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
