"""Tests for GEV distribution functions (stage GS1)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import genextreme, gumbel_r

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import gev, gumbel

SHAPES = (-0.25, 0.0, 0.15, 0.4)
LOCATIONS = (0.0, 50.0)
SCALES = (1.0, 12.5)


@pytest.mark.parametrize("xi", SHAPES)
@pytest.mark.parametrize("loc", LOCATIONS)
@pytest.mark.parametrize("scale", SCALES)
def test_cdf_sf_ppf_isf_match_scipy_genextreme(
    xi: float, loc: float, scale: float
) -> None:
    # SciPy shape c = -xi.
    c = -xi
    q = np.array([0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99])
    x = genextreme.ppf(q, c, loc=loc, scale=scale)
    np.testing.assert_allclose(
        cdf(x, loc, scale, xi), genextreme.cdf(x, c, loc=loc, scale=scale),
        rtol=1e-10, atol=1e-12,
    )
    np.testing.assert_allclose(
        sf(x, loc, scale, xi), genextreme.sf(x, c, loc=loc, scale=scale),
        rtol=1e-10, atol=1e-12,
    )
    np.testing.assert_allclose(
        ppf(q, loc, scale, xi), x, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        isf(q, loc, scale, xi),
        genextreme.isf(q, c, loc=loc, scale=scale),
        rtol=1e-10, atol=1e-10,
    )


def test_shape_zero_matches_gumbel_exactly() -> None:
    q = np.array([1e-6, 0.01, 0.5, 0.99])
    x = np.array([-10.0, 0.0, 20.0, 100.0])
    for xi in (0.0, 1e-16, -1e-16):
        np.testing.assert_allclose(cdf(x, 10.0, 3.0, xi), gumbel.cdf(x, 10.0, 3.0))
        np.testing.assert_allclose(sf(x, 10.0, 3.0, xi), gumbel.sf(x, 10.0, 3.0))
        np.testing.assert_allclose(ppf(q, 10.0, 3.0, xi), gumbel.ppf(q, 10.0, 3.0))
        np.testing.assert_allclose(isf(q, 10.0, 3.0, xi), gumbel.isf(q, 10.0, 3.0))
    np.testing.assert_allclose(
        ppf(q, 10.0, 3.0, 0.0), gumbel_r.ppf(q, loc=10.0, scale=3.0), rtol=1e-12
    )


def test_cdf_ppf_round_trip() -> None:
    for xi in (-0.3, 0.0, 0.25):
        q = np.array([0.02, 0.1, 0.5, 0.9, 0.98])
        values = ppf(q, 5.0, 2.0, xi)
        np.testing.assert_allclose(cdf(values, 5.0, 2.0, xi), q, rtol=1e-10)
        np.testing.assert_allclose(sf(isf(q, 5.0, 2.0, xi), 5.0, 2.0, xi), q, rtol=1e-10)


def test_support_boundaries() -> None:
    # xi > 0: lower bound loc - scale/xi; xi < 0: upper bound loc - scale/xi.
    assert cdf(-100.0, 10.0, 2.0, 0.2) == 0.0
    assert sf(-100.0, 10.0, 2.0, 0.2) == 1.0
    assert cdf(100.0, 10.0, 2.0, -0.2) == 1.0
    assert sf(100.0, 10.0, 2.0, -0.2) == 0.0


def test_scalar_and_array_shapes() -> None:
    assert isinstance(cdf(0.0, 0.0, 1.0, 0.2), float)
    assert isinstance(ppf(0.5, 0.0, 1.0, 0.2), float)
    q = np.linspace(0.1, 0.9, 6).reshape(2, 3)
    result = ppf(q, 0.0, 1.0, 0.2)
    assert result.shape == q.shape


@pytest.mark.parametrize("bad", [np.nan, np.inf, [0.1, 0.2]])
@pytest.mark.parametrize("func", [gev.cdf, gev.ppf])
def test_invalid_shape_rejected(func: object, bad: object) -> None:
    with pytest.raises(ValueError):
        func(0.5, 0.0, 1.0, bad)  # type: ignore[operator]


@pytest.mark.parametrize("bad_q", [0.0, 1.0, -0.1, np.nan])
def test_invalid_probabilities_rejected(bad_q: float) -> None:
    with pytest.raises(ValueError):
        ppf(bad_q, 0.0, 1.0, 0.2)
