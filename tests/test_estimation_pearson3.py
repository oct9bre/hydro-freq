"""Tests for the three Pearson III estimators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearson3

from hydro_freq.analysis import return_period_table
from hydro_freq.distributions import ppf
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.pearson3 import (
    PEARSON3_ESTIMATORS,
    Pearson3Fit,
    fit_pearson3,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)

SAMPLE = np.array([12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0])


def _sample(skew: float = 1.0) -> np.ndarray:
    return pearson3.rvs(skew, loc=50.0, scale=12.0, size=50000, random_state=17)


@pytest.mark.parametrize("skew", [-0.8, 0.5, 1.5])
def test_pwm_recovers_parameters(skew: float) -> None:
    fit = probability_weighted_moments(_sample(skew))
    assert fit.family == "pearson3"
    assert fit.n_parameters == 3
    assert fit.shape == pytest.approx(skew, abs=0.12)
    assert fit.loc == pytest.approx(50.0, abs=2.0)
    assert fit.scale == pytest.approx(12.0, rel=0.12)


@pytest.mark.parametrize("skew", [-1.0, 1.0])
def test_mom_and_mle_recover_parameters(skew: float) -> None:
    x = _sample(skew)
    mom, mle = method_of_moments(x), maximum_likelihood(x)
    assert mom.shape == pytest.approx(skew, abs=0.15)
    assert mom.scale == pytest.approx(12.0, rel=0.1)
    assert mle.converged is True
    assert mle.shape == pytest.approx(skew, abs=0.15)
    assert mle.scale == pytest.approx(12.0, rel=0.1)
    assert mle.loc == pytest.approx(50.0, abs=2.0)


def test_log_likelihood_matches_scipy() -> None:
    x = _sample(0.7)
    expected = float(np.sum(pearson3.logpdf(x, 0.7, loc=50.0, scale=12.0)))
    assert log_likelihood(x, 50.0, 12.0, 0.7) == pytest.approx(expected, rel=1e-12)
    fit = maximum_likelihood(x)
    assert fit.log_likelihood == pytest.approx(
        log_likelihood(x, fit.loc, fit.scale, fit.shape), rel=1e-10
    )


def test_fit_dispatch_and_validation() -> None:
    assert set(PEARSON3_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in ("mom", "pwm"):
        assert fit_pearson3(SAMPLE, method).method == method
    # This small sample has no interior Pearson III MLE; rejection is the
    # correct behaviour, not a silently stalled optimiser result.
    with pytest.raises(RuntimeError, match="no interior maximum|skew"):
        fit_pearson3(SAMPLE, "mle")
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_pearson3(SAMPLE, "normal")
    for estimator in (method_of_moments, maximum_likelihood, probability_weighted_moments):
        with pytest.raises((ValueError, TypeError)):
            estimator([1.0, np.nan, 3.0])  # type: ignore[operator]


def test_return_period_quantiles_match_distribution() -> None:
    fit = fit_distribution(SAMPLE, "pearson3", "mom")
    table = return_period_table(fit, [2, 10, 100])
    q = 1.0 - 1.0 / table["return_period_years"].to_numpy()
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        ppf(q, fit.loc, fit.scale, fit.shape, family="pearson3"),
    )


def test_fit_contract() -> None:
    fit = Pearson3Fit(loc=0.0, scale=1.0, shape=0.5, method="mom", sample_size=3)
    assert fit.family == "pearson3"
    assert fit.n_parameters == 3


def test_pearson3_overflowing_moments_raise_clear_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(np.array([1e308, 1.2e308, 1.4e308]))


def test_pearson3_mle_reports_no_interior_maximum_on_short_sample() -> None:
    with pytest.raises(RuntimeError, match="no interior maximum"):
        maximum_likelihood(SAMPLE)

def test_mle_can_start_from_mom_fit_outside_support() -> None:
    # MoM support excludes the minimum observation, so MoM itself must reject
    # this fit; MLE must still nudge the start inside the support and reach
    # the interior maximum rather than failing on the MoM support check.
    x = np.array([
        1.6706055390247376, 1.9689452740874387, 2.533778115421866,
        1.7056462707181645, 5.738256593632675, 3.935162441591637,
        1.7600878228487438, 2.5837649318435254, 2.453095353970024,
        2.3549782778883404, 2.098573868388342, 0.27772171481399516,
        1.603704192250722, 2.431333349072626, 1.1384629167448972,
    ])
    with pytest.raises(ValueError, match="support"):
        method_of_moments(x)
    fit = maximum_likelihood(x)
    assert fit.converged is True
    assert abs(fit.shape) < 2
    assert np.isfinite(fit.log_likelihood)
