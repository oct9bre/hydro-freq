"""Tests for the three Log-Normal estimators (E3)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import lognorm

from hydro_freq.analysis import return_period_table
from hydro_freq.data import AMSData
from hydro_freq.diagnostics import goodness_of_fit
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.lognormal import (
    LOGNORMAL_ESTIMATORS,
    LognormalFit,
    fit_lognormal,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)
from hydro_freq.report import build_report, report_to_dict

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def _positive_sample() -> np.ndarray:
    return np.exp(np.random.default_rng(11).normal(np.log(50.0), 0.4, size=50000))


def test_mom_and_mle_recover_log_space_parameters() -> None:
    x = _positive_sample()
    mom, mle = method_of_moments(x), maximum_likelihood(x)
    assert mom.loc == mle.loc == 0.0
    assert mom.scale == pytest.approx(50.0, rel=0.02)
    assert mle.scale == pytest.approx(50.0, rel=0.02)
    assert mom.shape == pytest.approx(0.4, rel=0.02)
    assert mle.shape == pytest.approx(0.4, rel=0.02)
    assert mom.method == "mom" and mle.method == "mle"
    assert mom.n_parameters == 2 and mom.family == "lognormal"
    assert mle.converged is True


def test_mle_matches_scipy_with_fixed_threshold() -> None:
    fit = maximum_likelihood(SAMPLE)
    s, loc, scale = lognorm.fit(SAMPLE, floc=0)
    assert fit.shape == pytest.approx(s, rel=1e-12)
    assert fit.scale == pytest.approx(scale, rel=1e-12)
    assert loc == 0.0


def test_pwm_recovers_shape_from_log_l_moments() -> None:
    x = _positive_sample()
    fit = probability_weighted_moments(x)
    logs = np.sort(np.log(x))
    n = logs.size
    j = np.arange(n)
    b0 = logs.mean()
    b1 = np.mean((j / (n - 1)) * logs)
    l2 = 2.0 * b1 - b0
    assert fit.shape == pytest.approx(l2 * np.sqrt(np.pi), rel=1e-12)
    assert fit.scale == pytest.approx(np.exp(b0), rel=1e-12)
    assert fit.shape == pytest.approx(0.4, rel=0.02)


def test_log_likelihood_matches_scipy_logpdf() -> None:
    expected = float(np.sum(lognorm.logpdf(SAMPLE, 0.3, loc=0.0, scale=140.0)))
    assert log_likelihood(SAMPLE, 0.0, 140.0, 0.3) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("bad", [[1.0, 0.0, 3.0], [-1.0, 2.0, 3.0], [1.0, 2.0]])
def test_non_positive_observations_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        maximum_likelihood(bad)


@pytest.mark.parametrize("estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments])
def test_all_estimators_validate_input(estimator: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        estimator([1.0, np.nan, 3.0])  # type: ignore[operator]


def test_fit_dispatch() -> None:
    assert set(LOGNORMAL_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in LOGNORMAL_ESTIMATORS:
        assert fit_lognormal(SAMPLE, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_lognormal(SAMPLE, "gamma")


def test_lognormal_integration() -> None:
    fit = fit_distribution(SAMPLE, "lognormal", "mle")
    table = return_period_table(fit, [2, 10, 100])
    q = np.array([0.5, 0.9, 0.99])
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        lognorm.ppf(q, fit.shape, loc=0.0, scale=fit.scale),
    )
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    report = build_report(data, fit)
    payload = report_to_dict(report)
    assert payload["fit"]["distribution"] == "lognormal"
    assert payload["information_criteria"]["k"] == 2
    json.dumps(payload, allow_nan=False)
    kwargs = {"n_bootstrap": 100, "random_state": 6}
    assert goodness_of_fit(SAMPLE, fit, **kwargs) == goodness_of_fit(SAMPLE, fit, **kwargs)


def test_lognormal_fit_contract() -> None:
    fit = LognormalFit(loc=0.0, scale=50.0, shape=0.4, method="mom", sample_size=3)
    assert fit.family == "lognormal"
    assert fit.n_parameters == 2


def test_lognormal_reduced_variates_are_log_space_z_scores() -> None:
    from scipy.stats import norm

    from hydro_freq import distributions
    from hydro_freq.analysis import return_period_table

    fit = fit_distribution(SAMPLE, "lognormal", "mle")
    q = np.array([0.5, 0.9, 0.99, 0.999])
    reduced = distributions.reduced_variates(q, fit)
    np.testing.assert_allclose(reduced, norm.ppf(q), rtol=1e-10)
    np.testing.assert_allclose(
        distributions.quantiles(q, fit),
        distributions.ppf(q, fit.loc, fit.scale, fit.shape, family="lognormal"),
        rtol=1e-12,
    )
    table = return_period_table(fit, [2.0, 10.0, 100.0])
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        distributions.ppf(
            1.0 - 1.0 / np.array([2.0, 10.0, 100.0]),
            fit.loc, fit.scale, fit.shape, family="lognormal",
        ),
        rtol=1e-12,
    )


def test_lognormal_validate_shape_rejects_non_finite_values() -> None:
    from hydro_freq.estimation.lognormal import validate_shape

    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite or non-positive"):
            validate_shape(bad)
