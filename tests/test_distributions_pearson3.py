"""Tests for the pure Pearson III distribution functions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearson3

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import pearson3 as pearson3_distribution


@pytest.mark.parametrize("shape", [-1.5, 0.0, 0.8, 2.0])
@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (50.0, 12.0)])
def test_pearson3_matches_scipy(shape: float, loc: float, scale: float) -> None:
    x = np.linspace(-60.0, 160.0, 101)
    q = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(
        cdf(x, loc, scale, shape, family="pearson3"),
        pearson3.cdf(x, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        sf(x, loc, scale, shape, family="pearson3"),
        pearson3.sf(x, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        ppf(q, loc, scale, shape, family="pearson3"),
        pearson3.ppf(q, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        isf(q, loc, scale, shape, family="pearson3"),
        pearson3.isf(q, shape, loc=loc, scale=scale),
    )


def test_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 10.0, 3.0, 1.0, family="pearson3")
    np.testing.assert_allclose(cdf(values, 10.0, 3.0, 1.0, family="pearson3"), q)
    assert isinstance(cdf(0.0, 0.0, 1.0, family="pearson3"), float)
    assert isinstance(ppf(0.5, 0.0, 1.0, family="pearson3"), float)


@pytest.mark.parametrize("bad", [np.nan, np.inf, [1.0, 2.0]])
def test_invalid_skew_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        pearson3_distribution.cdf(0.0, 0.0, 1.0, bad)
