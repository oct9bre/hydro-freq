"""Empirical plotting positions for an annual maximum series.

Observations are sorted ascending and ranked ``i = 1 ... n``.  Tied
observations share their average rank (for example ranks 1 and 2 become 1.5
each), so they also share the same plotting position and return period.
These are *empirical* non-exceedance probabilities and must not be confused
with fitted Gumbel probabilities from :mod:`hydro_freq.analysis`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from hydro_freq.data import validate_ams


def weibull(ranks: np.ndarray, n: int) -> np.ndarray:
    """Weibull plotting position ``i / (n + 1)``."""
    return ranks / (n + 1.0)


def hazen(ranks: np.ndarray, n: int) -> np.ndarray:
    """Hazen plotting position ``(i - 0.5) / n``."""
    return (ranks - 0.5) / n


def cunnane(ranks: np.ndarray, n: int) -> np.ndarray:
    """Cunnane plotting position ``(i - 0.4) / (n + 0.2)``."""
    return (ranks - 0.4) / (n + 0.2)


def gringorten(ranks: np.ndarray, n: int) -> np.ndarray:
    """Gringorten plotting position ``(i - 0.44) / (n + 0.12)``."""
    return (ranks - 0.44) / (n + 0.12)


PLOTTING_POSITION_FORMULAS: dict[
    str, Callable[[np.ndarray, int], np.ndarray]
] = {
    "weibull": weibull,
    "hazen": hazen,
    "cunnane": cunnane,
    "gringorten": gringorten,
}


def plotting_positions(
    values: Sequence[Any], method: str = "weibull"
) -> pd.DataFrame:
    """Return empirical plotting positions for a validated AMS.

    Parameters
    ----------
    values:
        One-dimensional sample; sorted ascending internally.
    method:
        One of ``"weibull"``, ``"hazen"``, ``"cunnane"``, ``"gringorten"``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``rank``, ``observed_value``, ``non_exceedance_probability``,
        ``empirical_return_period`` (``1 / (1 - q)``).  Tied observations
        receive their average rank.
    """
    try:
        formula = PLOTTING_POSITION_FORMULAS[method]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Unknown plotting position {method!r}; choose from "
            f"{sorted(PLOTTING_POSITION_FORMULAS)}."
        ) from exc

    x = np.sort(validate_ams(values, label="values"))
    n = x.size
    _, counts = np.unique(x, return_counts=True)
    ends = np.cumsum(counts, dtype=float)
    starts = ends - counts + 1.0
    average_ranks = (starts + ends) / 2.0
    ranks = np.repeat(average_ranks, counts)
    q = np.asarray(formula(ranks, n), dtype=float)
    if not np.all((q > 0.0) & (q < 1.0)):
        raise RuntimeError(f"{method} produced out-of-range probabilities.")
    return pd.DataFrame(
        {
            "rank": ranks,
            "observed_value": x,
            "non_exceedance_probability": q,
            "empirical_return_period": 1.0 / (1.0 - q),
        }
    )
