"""Tests for the three Normal estimators (E2)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import norm

from hydro_freq.analysis import return_period_table
from hydro_freq.data import AMSData
from hydro_freq.diagnostics import goodness_of_fit
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.normal import (
    NORMAL_ESTIMATORS,
    NormalFit,
    fit_normal,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)
from hydro_freq.report import build_report, report_to_dict

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def test_mom_uses_ddof_one_and_mle_uses_ddof_zero() -> None:
    mom, mle = method_of_moments(SAMPLE), maximum_likelihood(SAMPLE)
    assert mom.scale == pytest.approx(np.std(SAMPLE, ddof=1), rel=1e-14)
    assert mle.scale == pytest.approx(np.std(SAMPLE, ddof=0), rel=1e-14)
    assert mom.loc == mle.loc == pytest.approx(np.mean(SAMPLE))
    assert mom.method == "mom" and mle.method == "mle"
    assert mom.n_parameters == 2 and mom.family == "normal"
    assert mle.converged is True
    assert mle.log_likelihood == pytest.approx(
        float(np.sum(norm.logpdf(SAMPLE, np.mean(SAMPLE), np.std(SAMPLE, ddof=0)))),
        rel=1e-12,
    )


def test_mle_matches_scipy_fit() -> None:
    fit = maximum_likelihood(SAMPLE)
    reference = norm.fit(SAMPLE)
    assert fit.loc == pytest.approx(reference[0], rel=1e-14)
    assert fit.scale == pytest.approx(reference[1], rel=1e-14)


def test_pwm_matches_l_moment_formula_on_large_sample() -> None:
    x = np.random.default_rng(4).normal(50.0, 12.0, size=50000)
    fit = probability_weighted_moments(x)
    assert fit.loc == pytest.approx(50.0, abs=0.3)
    assert fit.scale == pytest.approx(12.0, rel=0.02)
    x_sorted = np.sort(x)
    n = x_sorted.size
    j = np.arange(n)
    b0 = x_sorted.mean()
    b1 = np.mean((j / (n - 1)) * x_sorted)
    assert fit.scale == pytest.approx((2.0 * b1 - b0) * np.sqrt(np.pi), rel=1e-12)


def test_log_likelihood_matches_scipy_logpdf() -> None:
    expected = float(np.sum(norm.logpdf(SAMPLE, 140.0, 18.0)))
    assert log_likelihood(SAMPLE, 140.0, 18.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments])
@pytest.mark.parametrize("bad", [[1.0, 2.0], [1.0, np.nan, 3.0], [5.0, 5.0, 5.0]])
def test_estimators_validate_input(estimator: object, bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        estimator(bad)  # type: ignore[operator]


def test_fit_normal_dispatch() -> None:
    assert set(NORMAL_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in NORMAL_ESTIMATORS:
        assert fit_normal(SAMPLE, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_normal(SAMPLE, "gev")


def test_normal_return_periods_and_report() -> None:
    fit = fit_distribution(SAMPLE, "normal", "mle")
    table = return_period_table(fit, [2, 10, 100])
    q = np.array([0.5, 0.9, 0.99])
    np.testing.assert_allclose(table["quantile"].to_numpy(), norm.ppf(q, fit.loc, fit.scale))
    np.testing.assert_allclose(
        table["reduced_variate"].to_numpy(),
        (table["quantile"].to_numpy() - fit.loc) / fit.scale,
    )
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    report = build_report(data, fit)
    assert report.information_criteria["k"] == 2
    payload = report_to_dict(report)
    assert payload["fit"]["distribution"] == "normal"
    assert payload["fit"]["log_likelihood"] is not None
    json.dumps(payload, allow_nan=False)


def test_normal_bootstrap_gof_is_reproducible() -> None:
    fit = fit_distribution(SAMPLE, "normal", "mom")
    kwargs = {"n_bootstrap": 100, "random_state": 8}
    first = goodness_of_fit(SAMPLE, fit, **kwargs)
    second = goodness_of_fit(SAMPLE, fit, **kwargs)
    assert first == second
    assert first["ks"].estimator == "mom"
    assert first["ks"].n_successful + first["ks"].n_failed + first["ks"].n_skipped == 100


def test_normal_fit_dataclass_contract() -> None:
    fit = NormalFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    assert fit.family == "normal"
    assert fit.shape == 0.0
    assert fit.n_parameters == 2


def test_normal_overflowing_moments_raise_clear_error() -> None:
    sample = np.array([1e308, 1.2e308, 1.4e308])
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(sample)
    with pytest.raises(ValueError, match="non-finite"):
        maximum_likelihood(sample)
    with pytest.raises(ValueError, match="non-positive|non-finite"):
        probability_weighted_moments(np.array([-1e308, 1e308, 1.7e308]))
