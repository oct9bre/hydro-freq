"""Tests for the pure Normal distribution functions (E2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import normal


@pytest.mark.parametrize("loc", [0.0, 50.0])
@pytest.mark.parametrize("scale", [1.0, 12.5])
def test_normal_functions_match_scipy(loc: float, scale: float) -> None:
    x = np.linspace(-60.0, 160.0, 101)
    q = np.linspace(0.01, 0.99, 99)
    np.testing.assert_allclose(cdf(x, loc, scale, family="normal"), norm.cdf(x, loc, scale))
    np.testing.assert_allclose(sf(x, loc, scale, family="normal"), norm.sf(x, loc, scale))
    np.testing.assert_allclose(ppf(q, loc, scale, family="normal"), norm.ppf(q, loc, scale))
    np.testing.assert_allclose(isf(q, loc, scale, family="normal"), norm.isf(q, loc, scale))


def test_normal_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 10.0, 3.0, family="normal")
    np.testing.assert_allclose(cdf(values, 10.0, 3.0, family="normal"), q)
    assert isinstance(cdf(0.0, 0.0, 1.0, family="normal"), float)
    assert isinstance(ppf(0.5, 0.0, 1.0, family="normal"), float)


def test_normal_shape_argument_is_ignored_but_validated_range_is_not() -> None:
    assert cdf(0.0, 0.0, 1.0, shape=99.0, family="normal") == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        cdf(0.0, 0.0, bad, family="normal")


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, np.nan])
def test_invalid_probabilities_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        ppf(bad, 0.0, 1.0, family="normal")


def test_normal_module_functions_directly() -> None:
    q = np.linspace(0.1, 0.9, 5)
    np.testing.assert_allclose(normal.ppf(q, 5.0, 2.0), norm.ppf(q, 5.0, 2.0))
