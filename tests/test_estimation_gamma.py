"""Tests for the three Gamma estimators (E4)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.special import gammaln
from scipy.stats import gamma as scipy_gamma

from hydro_freq.analysis import return_period_table
from hydro_freq.data import AMSData
from hydro_freq.diagnostics import goodness_of_fit
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.gamma import (
    GAMMA_ESTIMATORS,
    GammaFit,
    fit_gamma,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)
from hydro_freq.report import build_report, report_to_dict

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def _sample() -> np.ndarray:
    return scipy_gamma.rvs(2.5, scale=8.0, size=50000, random_state=31)


def test_mom_recovers_parameters_from_large_sample() -> None:
    fit = method_of_moments(_sample())
    assert fit.loc == 0.0
    assert fit.shape == pytest.approx(2.5, rel=0.03)
    assert fit.scale == pytest.approx(8.0, rel=0.03)
    assert fit.family == "gamma" and fit.n_parameters == 2


def test_mle_matches_scipy_with_fixed_threshold() -> None:
    x = SAMPLE
    fit = maximum_likelihood(x)
    shape, loc, scale = scipy_gamma.fit(x, floc=0)
    assert fit.converged is True
    assert fit.shape == pytest.approx(shape, rel=1e-4)
    assert fit.scale == pytest.approx(scale, rel=1e-4)


def test_mle_recovers_parameters_from_large_sample() -> None:
    fit = maximum_likelihood(_sample())
    assert fit.shape == pytest.approx(2.5, rel=0.03)
    assert fit.scale == pytest.approx(8.0, rel=0.03)


def test_pwm_matches_verified_l_moment_formula() -> None:
    x = np.sort(_sample())
    n = x.size
    j = np.arange(n)
    b0 = float(np.mean(x))
    b1 = float(np.mean((j / (n - 1.0)) * x))
    l1, l2 = b0, 2.0 * b1 - b0
    fit = probability_weighted_moments(x)
    ratio = float(
        np.exp(gammaln(fit.shape + 0.5) - gammaln(fit.shape))
        / (fit.shape * np.sqrt(np.pi))
    )
    assert ratio == pytest.approx(l2 / l1, rel=1e-10)
    assert fit.scale == pytest.approx(l1 / fit.shape, rel=1e-12)
    assert fit.shape == pytest.approx(2.5, rel=0.03)


def test_log_likelihood_matches_scipy_logpdf() -> None:
    expected = float(np.sum(scipy_gamma.logpdf(SAMPLE, 2.0, loc=0.0, scale=10.0)))
    assert log_likelihood(SAMPLE, 0.0, 10.0, 2.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("bad", [[1.0, 0.0, 3.0], [-1.0, 2.0, 3.0], [1.0, 2.0]])
def test_non_positive_observations_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        maximum_likelihood(bad)


@pytest.mark.parametrize("estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments])
def test_all_estimators_validate_input(estimator: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        estimator([1.0, np.nan, 3.0])  # type: ignore[operator]


def test_fit_dispatch() -> None:
    assert set(GAMMA_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in GAMMA_ESTIMATORS:
        assert fit_gamma(SAMPLE, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_gamma(SAMPLE, "weibull")


def test_gamma_integration() -> None:
    fit = fit_distribution(SAMPLE, "gamma", "mle")
    table = return_period_table(fit, [2, 10, 100])
    q = np.array([0.5, 0.9, 0.99])
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        scipy_gamma.ppf(q, fit.shape, loc=0.0, scale=fit.scale),
    )
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    payload = report_to_dict(build_report(data, fit))
    assert payload["fit"]["distribution"] == "gamma"
    assert payload["information_criteria"]["k"] == 2
    json.dumps(payload, allow_nan=False)
    kwargs = {"n_bootstrap": 100, "random_state": 14}
    assert goodness_of_fit(SAMPLE, fit, **kwargs) == goodness_of_fit(SAMPLE, fit, **kwargs)


def test_gamma_fit_contract() -> None:
    fit = GammaFit(loc=0.0, scale=8.0, shape=2.5, method="mom", sample_size=3)
    assert fit.family == "gamma"
    assert fit.n_parameters == 2


def test_gamma_overflowing_moments_raise_clear_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(np.array([1e308, 1.2e308, 1.4e308]))
