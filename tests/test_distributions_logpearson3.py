"""Tests for the pure base-10 Log-Pearson III distribution functions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearson3

from hydro_freq.distributions import cdf, isf, ppf, sf
from hydro_freq.distributions import logpearson3 as lp3_distribution


@pytest.mark.parametrize("shape", [-0.8, 0.0, 0.5, 1.5])
@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (1.5, 0.25)])
def test_logpearson3_matches_scipy(shape: float, loc: float, scale: float) -> None:
    x = np.geomspace(0.05, 200.0, 101)
    q = np.linspace(0.01, 0.99, 99)
    logs = np.log10(x)
    np.testing.assert_allclose(
        cdf(x, loc, scale, shape, family="logpearson3"),
        pearson3.cdf(logs, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        sf(x, loc, scale, shape, family="logpearson3"),
        pearson3.sf(logs, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        ppf(q, loc, scale, shape, family="logpearson3"),
        10.0 ** pearson3.ppf(q, shape, loc=loc, scale=scale),
    )
    np.testing.assert_allclose(
        isf(q, loc, scale, shape, family="logpearson3"),
        10.0 ** pearson3.isf(q, shape, loc=loc, scale=scale),
    )


def test_round_trip_and_scalar() -> None:
    q = np.array([0.01, 0.5, 0.99])
    values = ppf(q, 1.0, 0.3, 0.4, family="logpearson3")
    np.testing.assert_allclose(cdf(values, 1.0, 0.3, 0.4, family="logpearson3"), q)
    assert isinstance(cdf(10.0, 1.0, 0.3, family="logpearson3"), float)
    assert isinstance(ppf(0.5, 1.0, 0.3, family="logpearson3"), float)


@pytest.mark.parametrize("bad", [0.0, -1.0, [10.0, -2.0, 20.0]])
def test_non_positive_values_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        lp3_distribution.cdf(bad, 1.0, 0.3, 0.4)
