"""Tests for pure Gumbel distribution functions (stage 2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import gumbel_r

from hydro_freq.distributions.gumbel import cdf, isf, ppf, sf

LOCATIONS = (0.0, 12.5, -30.0)
SCALES = (0.5, 1.0, 7.25)


@pytest.mark.parametrize("loc", LOCATIONS)
@pytest.mark.parametrize("scale", SCALES)
def test_cdf_matches_scipy(loc: float, scale: float) -> None:
    x = np.linspace(-80.0, 80.0, 101)
    np.testing.assert_allclose(
        cdf(x, loc, scale), gumbel_r.cdf(x, loc=loc, scale=scale), rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("loc", LOCATIONS)
@pytest.mark.parametrize("scale", SCALES)
def test_sf_matches_scipy(loc: float, scale: float) -> None:
    x = np.linspace(-80.0, 80.0, 101)
    np.testing.assert_allclose(
        sf(x, loc, scale), gumbel_r.sf(x, loc=loc, scale=scale), rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("loc", LOCATIONS)
@pytest.mark.parametrize("scale", SCALES)
def test_ppf_and_isf_match_scipy(loc: float, scale: float) -> None:
    q = np.linspace(0.001, 0.999, 99)
    np.testing.assert_allclose(
        ppf(q, loc, scale), gumbel_r.ppf(q, loc=loc, scale=scale), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        isf(q, loc, scale), gumbel_r.isf(q, loc=loc, scale=scale), rtol=1e-12, atol=1e-12
    )


def test_cdf_ppf_round_trip() -> None:
    q = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    np.testing.assert_allclose(cdf(ppf(q, 10.0, 3.0), 10.0, 3.0), q, rtol=1e-12)
    np.testing.assert_allclose(sf(isf(q, 10.0, 3.0), 10.0, 3.0), q, rtol=1e-12)


def test_isf_is_ppf_of_complement() -> None:
    q = np.array([1e-6, 0.05, 0.5, 0.95, 1 - 1e-6])
    # ppf(1 - q) loses precision for very small q because of the subtraction;
    # the SciPy comparison below checks the extreme tail directly.
    np.testing.assert_allclose(isf(q, 5.0, 2.0), ppf(1.0 - q, 5.0, 2.0), rtol=1e-10)
    extreme = np.array([1e-12, 1e-9, 1 - 1e-12])
    np.testing.assert_allclose(
        isf(extreme, 5.0, 2.0),
        gumbel_r.isf(extreme, loc=5.0, scale=2.0),
        rtol=1e-12,
        atol=1e-12,
    )


def test_scalar_input_returns_scalar_and_preserves_formula() -> None:
    assert isinstance(cdf(0.0), float)
    assert isinstance(sf(0.0), float)
    assert isinstance(ppf(0.5), float)
    assert isinstance(isf(0.5), float)
    # Median of standard Gumbel: -ln(ln(2)) ~= 0.3665129206.
    assert ppf(0.5) == pytest.approx(0.36651292058166435, rel=1e-12)
    assert cdf(0.0) == pytest.approx(np.exp(-1.0), rel=1e-12)
    assert sf(0.0) == pytest.approx(1.0 - np.exp(-1.0), rel=1e-12)


def test_array_shape_is_preserved() -> None:
    x = np.linspace(-2.0, 2.0, 6).reshape(2, 3)
    q = np.linspace(0.1, 0.9, 6).reshape(3, 2)
    results = [
        (cdf(x, 1.0, 2.0), x.shape),
        (sf(x, 1.0, 2.0), x.shape),
        (ppf(q, 1.0, 2.0), q.shape),
        (isf(q, 1.0, 2.0), q.shape),
    ]
    for result, expected_shape in results:
        assert isinstance(result, np.ndarray)
        assert result.shape == expected_shape


def test_infinite_x_endpoints() -> None:
    assert cdf(-np.inf) == 0.0
    assert cdf(np.inf) == 1.0
    assert sf(-np.inf) == 1.0
    assert sf(np.inf) == 0.0


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, np.nan, np.inf, [1.0, 2.0]])
@pytest.mark.parametrize("func", [cdf, sf, ppf, isf])
def test_invalid_scale_rejected(func: object, bad_scale: object) -> None:
    arg = 0.5 if func in (ppf, isf) else 0.0
    with pytest.raises(ValueError):
        func(arg, 0.0, bad_scale)  # type: ignore[operator]


@pytest.mark.parametrize("bad_loc", [np.nan, np.inf, -np.inf, [0.0, 1.0]])
def test_invalid_loc_rejected(bad_loc: object) -> None:
    with pytest.raises(ValueError):
        cdf(0.0, bad_loc, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_q", [0.0, 1.0, -0.1, 1.1, np.nan, [0.1, 1.0]])
@pytest.mark.parametrize("func", [ppf, isf])
def test_invalid_probabilities_rejected(func: object, bad_q: object) -> None:
    with pytest.raises(ValueError):
        func(bad_q)  # type: ignore[operator]
