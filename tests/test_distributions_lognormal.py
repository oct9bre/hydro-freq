"""Tests for the pure Log-Normal distribution functions (E3)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import lognorm

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import lognormal


@pytest.mark.parametrize("shape", [0.2, 1.0, 1.5])
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_lognormal_functions_match_scipy(shape: float, scale: float) -> None:
    x = np.linspace(0.1, 500.0, 101)
    q = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(
        cdf(x, 0.0, scale, shape, family="lognormal"),
        lognorm.cdf(x, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        sf(x, 0.0, scale, shape, family="lognormal"),
        lognorm.sf(x, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        ppf(q, 0.0, scale, shape, family="lognormal"),
        lognorm.ppf(q, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        isf(q, 0.0, scale, shape, family="lognormal"),
        lognorm.isf(q, shape, loc=0.0, scale=scale),
    )


def test_lognormal_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 0.0, 50.0, 0.4, family="lognormal")
    np.testing.assert_allclose(cdf(values, 0.0, 50.0, 0.4, family="lognormal"), q)
    assert isinstance(cdf(10.0, 0.0, 50.0, 0.4, family="lognormal"), float)
    assert isinstance(ppf(0.5, 0.0, 50.0, 0.4, family="lognormal"), float)


@pytest.mark.parametrize("bad_loc", [1.0, -1.0])
def test_nonzero_threshold_rejected(bad_loc: float) -> None:
    with pytest.raises(ValueError, match="threshold loc must be 0"):
        cdf(10.0, bad_loc, 50.0, 0.4, family="lognormal")


@pytest.mark.parametrize("bad_shape", [0.0, -1.0, np.nan, np.inf])
def test_invalid_shape_rejected(bad_shape: float) -> None:
    with pytest.raises(ValueError):
        lognormal.cdf(10.0, 0.0, 50.0, bad_shape)
