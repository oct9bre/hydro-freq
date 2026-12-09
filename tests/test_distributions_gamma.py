"""Tests for the pure Gamma distribution functions (E4)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import gamma as scipy_gamma

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import gamma as gamma_distribution


@pytest.mark.parametrize("shape", [0.5, 2.0, 5.0])
@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_gamma_functions_match_scipy(shape: float, scale: float) -> None:
    x = np.linspace(0.1, 80.0, 101)
    q = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(
        cdf(x, 0.0, scale, shape, family="gamma"),
        scipy_gamma.cdf(x, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        sf(x, 0.0, scale, shape, family="gamma"),
        scipy_gamma.sf(x, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        ppf(q, 0.0, scale, shape, family="gamma"),
        scipy_gamma.ppf(q, shape, loc=0.0, scale=scale),
    )
    np.testing.assert_allclose(
        isf(q, 0.0, scale, shape, family="gamma"),
        scipy_gamma.isf(q, shape, loc=0.0, scale=scale),
    )


def test_gamma_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 0.0, 8.0, 2.0, family="gamma")
    np.testing.assert_allclose(cdf(values, 0.0, 8.0, 2.0, family="gamma"), q)
    assert isinstance(cdf(4.0, 0.0, 8.0, 2.0, family="gamma"), float)
    assert isinstance(ppf(0.5, 0.0, 8.0, 2.0, family="gamma"), float)


@pytest.mark.parametrize("bad_loc", [1.0, -1.0])
def test_nonzero_threshold_rejected(bad_loc: float) -> None:
    with pytest.raises(ValueError, match="threshold loc must be 0"):
        cdf(4.0, bad_loc, 8.0, 2.0, family="gamma")


@pytest.mark.parametrize("bad_shape", [0.0, -1.0, np.nan, np.inf])
def test_invalid_shape_rejected(bad_shape: float) -> None:
    with pytest.raises(ValueError):
        gamma_distribution.cdf(4.0, 0.0, 8.0, bad_shape)
