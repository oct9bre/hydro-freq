"""Tests for the pure three-parameter Log-Normal distribution functions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import lognorm

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import lognormal3 as ln3_distribution


@pytest.mark.parametrize("shape", [0.2, 0.6, 1.2])
@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (5.0, 40.0)])
def test_lognormal3_matches_scipy(shape: float, loc: float, scale: float) -> None:
    x = np.linspace(loc + 0.01, loc + 10 * scale, 101)
    q = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(
        cdf(x, loc, scale, shape, family="lognormal3"),
        lognorm.cdf(x, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        sf(x, loc, scale, shape, family="lognormal3"),
        lognorm.sf(x, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        ppf(q, loc, scale, shape, family="lognormal3"),
        lognorm.ppf(q, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        isf(q, loc, scale, shape, family="lognormal3"),
        lognorm.isf(q, shape, loc=loc, scale=scale),
    )


def test_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 5.0, 40.0, 0.5, family="lognormal3")
    np.testing.assert_allclose(cdf(values, 5.0, 40.0, 0.5, family="lognormal3"), q)
    assert isinstance(cdf(20.0, 5.0, 40.0, 0.5, family="lognormal3"), float)
    assert isinstance(ppf(0.5, 5.0, 40.0, 0.5, family="lognormal3"), float)


def test_values_below_threshold_rejected() -> None:
    with pytest.raises(ValueError, match="strictly above the threshold"):
        ln3_distribution.cdf([4.0, 10.0, 20.0], 5.0, 40.0, 0.5)
