"""Distribution function dispatch for Gumbel, GEV, and later families.

The public functions here accept a ``shape`` argument and a ``family`` name.
``family="gev"`` is the default because GEV with ``shape=0`` delegates to the
Gumbel core, so existing Gumbel-style calls with a zero shape keep working.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import gamma, gev, gumbel, lognormal, normal

_FAMILIES: dict[str, Any] = {
    "gumbel": gumbel,
    "gev": gev,
    "normal": normal,
    "lognormal": lognormal,
    "gamma": gamma,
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
    raise ValueError(f"Cannot simulate from unknown distribution family {family!r}.")


def available_families() -> list[str]:
    """Distribution family names currently registered."""
    return sorted(_FAMILIES)


__all__ = [
    "cdf", "sf", "ppf", "isf", "rvs", "available_families",
    "gev", "gumbel", "normal", "lognormal", "gamma",
]
