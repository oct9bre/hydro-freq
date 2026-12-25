"""Distribution function dispatch for Gumbel, GEV, and later families.

The public functions here accept a ``shape`` argument and a ``family`` name.
``family="gev"`` is the default because GEV with ``shape=0`` delegates to the
Gumbel core, so existing Gumbel-style calls with a zero shape keep working.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import gamma, gev, gumbel, lognormal, lognormal3, logpearson3, normal, pearson3
from .base import validate_probabilities

_FAMILIES: dict[str, Any] = {
    "gumbel": gumbel,
    "gev": gev,
    "normal": normal,
    "lognormal": lognormal,
    "gamma": gamma,
    "pearson3": pearson3,
    "logpearson3": logpearson3,
    "lognormal3": lognormal3,
}


def _register(family: str, module: Any) -> None:
    """Register a distribution module (used as new families are added)."""
    _FAMILIES[family] = module


def _module(family: str) -> Any:
    try:
        return _FAMILIES[family]
    except KeyError as exc:
        raise ValueError(
            f"Unknown distribution family {family!r}; available: {sorted(_FAMILIES)}."
        ) from exc


def _call(
    name: str,
    argument: ArrayLike,
    loc: float,
    scale: float,
    shape: float,
    family: str,
) -> float | np.ndarray:
    module = _module(family)
    if family == "gumbel":
        return getattr(module, name)(argument, loc, scale)
    return getattr(module, name)(argument, loc, scale, shape)


def cdf(
    x: ArrayLike, loc: float, scale: float, shape: float = 0.0, family: str = "gev"
) -> float | np.ndarray:
    return _call("cdf", x, loc, scale, shape, family)


def sf(
    x: ArrayLike, loc: float, scale: float, shape: float = 0.0, family: str = "gev"
) -> float | np.ndarray:
    return _call("sf", x, loc, scale, shape, family)


def ppf(
    q: ArrayLike, loc: float, scale: float, shape: float = 0.0, family: str = "gev"
) -> float | np.ndarray:
    return _call("ppf", q, loc, scale, shape, family)


def isf(
    q: ArrayLike, loc: float, scale: float, shape: float = 0.0, family: str = "gev"
) -> float | np.ndarray:
    return _call("isf", q, loc, scale, shape, family)


def rvs(rng: np.random.Generator, fit: Any, size: int) -> np.ndarray:
    """Draw ``size`` replicates from a fitted distribution.

    Gumbel and GEV keep their original random-number streams, so existing
    seeded results do not change when new families are added.
    """
    family = fit.family
    if family == "gumbel":
        return fit.loc + fit.scale * rng.gumbel(size=size)
    if family == "gev":
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=size)
        return np.asarray(ppf(u, fit.loc, fit.scale, fit.shape, family="gev"))
    if family == "normal":
        return rng.normal(fit.loc, fit.scale, size=size)
    if family == "lognormal":
        return np.exp(rng.normal(np.log(fit.scale), fit.shape, size=size))
    if family == "gamma":
        return rng.gamma(fit.shape, fit.scale, size=size)
    if family == "pearson3":
        return pearson3.rvs(fit.shape, loc=fit.loc, scale=fit.scale,
                            size=size, random_state=rng)
    if family == "logpearson3":
        return logpearson3.rvs(fit.shape, loc=fit.loc, scale=fit.scale,
                               size=size, random_state=rng)
    if family == "lognormal3":
        return lognormal3.rvs(fit.shape, loc=fit.loc, scale=fit.scale,
                              size=size, random_state=rng)
    raise ValueError(f"Cannot simulate from unknown distribution family {family!r}.")


def reduced_variates(q: ArrayLike, fit: Any) -> np.ndarray:
    """Reduced variates for probabilities ``q`` under a fitted distribution.

    Probabilities must satisfy ``0 < q < 1`` for every family.
    """
    q_arr, _ = validate_probabilities(q)
    if fit.family in {"gumbel", "gev"}:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_q = np.where(q_arr > 0.5, np.log1p(q_arr - 1.0), np.log(q_arr))
            y = -log_q
            xi = float(fit.shape)
            if abs(xi) < 1e-14:
                return np.asarray(-np.log(y), dtype=float)
            return np.asarray(np.expm1(-xi * np.log(y)) / xi, dtype=float)
    quantiles = np.asarray(ppf(q_arr, fit.loc, fit.scale, fit.shape, family=fit.family))
    if fit.family == "lognormal":
        return (np.log(quantiles) - np.log(fit.scale)) / fit.shape
    if fit.family == "lognormal3":
        return (np.log(quantiles - fit.loc) - np.log(fit.scale)) / fit.shape
    if fit.family == "logpearson3":
        return (np.log10(quantiles) - fit.loc) / fit.scale
    return (quantiles - fit.loc) / fit.scale


def quantiles(q: ArrayLike, fit: Any) -> np.ndarray:
    """Quantiles for probabilities ``q`` under a fitted distribution."""
    reduced = reduced_variates(q, fit)
    if fit.family == "lognormal":
        return fit.loc + fit.scale * np.exp(fit.shape * reduced)
    if fit.family == "lognormal3":
        return fit.loc + fit.scale * np.exp(fit.shape * reduced)
    if fit.family == "logpearson3":
        return 10.0 ** (fit.loc + fit.scale * reduced)
    return fit.loc + fit.scale * reduced


def available_families() -> list[str]:
    """Distribution family names currently registered."""
    return sorted(_FAMILIES)


__all__ = [
    "cdf", "sf", "ppf", "isf", "rvs", "reduced_variates", "quantiles",
    "available_families",
    "gev", "gumbel", "normal", "lognormal", "gamma", "pearson3",
    "logpearson3", "lognormal3",
]
