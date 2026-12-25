"""Tests for GEV support in analysis, diagnostics, uncertainty, report and CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import genextreme

from hydro_freq import distributions
from hydro_freq.analysis import (
    observed_value_probabilities,
    reduced_variates,
    return_period_table,
    validate_return_periods,
)
from hydro_freq.cli import main
from hydro_freq.data import AMSData
from hydro_freq.diagnostics import (
    anderson_darling_statistic,
    bootstrap_gof_pvalue,
    goodness_of_fit,
    kolmogorov_smirnov_statistic,
)
from hydro_freq.estimation import estimator_for_fit
from hydro_freq.estimation.gev import maximum_likelihood, probability_weighted_moments
from hydro_freq.report import build_report, report_to_dict
from hydro_freq.uncertainty import bootstrap_quantile_intervals

SAMPLE = np.array(
    [32.5, 29.1, 71.9, 37.3, 34.5, 85.9, 44.3, 104.4, 73.6, 68.5,
     60.5, 79.1, 108.0, 59.3, 31.5, 83.0, 39.6, 45.2, 86.2, 136.6]
)
FIT = maximum_likelihood(SAMPLE)
PERIODS = [5.0, 10.0, 50.0, 100.0, 1000.0]


def test_gev_return_period_table_matches_ppf() -> None:
    table = return_period_table(FIT, PERIODS)
    q = 1.0 - 1.0 / np.asarray(PERIODS)
    expected = distributions.ppf(q, FIT.loc, FIT.scale, FIT.shape)
    np.testing.assert_allclose(table["quantile"].to_numpy(), expected, rtol=1e-12)
    np.testing.assert_allclose(
        reduced_variates(np.asarray(PERIODS), FIT),
        table["reduced_variate"].to_numpy(),
        rtol=1e-12,
    )
    y = -np.log(q)
    np.testing.assert_allclose(
        table["reduced_variate"].to_numpy(),
        (y ** (-FIT.shape) - 1.0) / FIT.shape,
        rtol=1e-12,
    )
    assert np.all(np.diff(table["quantile"].to_numpy()) >= 0)


def test_gev_observed_probabilities() -> None:
    probs = observed_value_probabilities(SAMPLE, FIT)
    expected = genextreme.cdf(SAMPLE, -FIT.shape, loc=FIT.loc, scale=FIT.scale)
    np.testing.assert_allclose(
        probs["non_exceedance_probability"].to_numpy(), expected, rtol=1e-10
    )


def test_gev_statistics_match_independent_formula() -> None:
    x = np.sort(SAMPLE)
    f = genextreme.cdf(x, -FIT.shape, loc=FIT.loc, scale=FIT.scale)
    n = x.size
    i = np.arange(1, n + 1)
    expected_d = max(np.max(i / n - f), np.max(f - (i - 1) / n))
    expected_a2 = -n - np.sum(
        (2.0 * i - 1.0) * (np.log(f) + np.log1p(-f[::-1]))
    ) / n
    assert kolmogorov_smirnov_statistic(x, FIT) == pytest.approx(expected_d, rel=1e-12)
    assert anderson_darling_statistic(x, FIT) == pytest.approx(expected_a2, rel=1e-12)


def test_gev_bootstrap_gof_is_reproducible() -> None:
    kwargs = {"n_bootstrap": 100, "random_state": 12}
    first = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="ks", **kwargs)
    second = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="ks", **kwargs)
    assert first == second
    assert first.estimator == "mle"
    assert first.n_bootstrap == 100
    assert first.n_successful + first.n_failed + first.n_skipped == 100
    assert 0.0 < first.p_value <= 1.0
    assert goodness_of_fit(SAMPLE, FIT, **kwargs).keys() == {
        "ks", "anderson_darling", "chi2"
    }


def test_gev_bootstrap_intervals_are_ordered_and_reproducible() -> None:
    kwargs = {"n_bootstrap": 100, "random_state": 4}
    first = bootstrap_quantile_intervals(FIT, PERIODS, **kwargs)
    second = bootstrap_quantile_intervals(FIT, PERIODS, **kwargs)
    np.testing.assert_array_equal(first.lower, second.lower)
    np.testing.assert_array_equal(first.upper, second.upper)
    assert np.all(first.lower <= first.upper)
    assert first.estimator == "mle"
    assert first.n_successful + first.n_failed + first.n_skipped == 100


def test_report_for_gev_uses_three_parameters() -> None:
    data = AMSData(values=SAMPLE, name="GEV", imported_count=SAMPLE.size,
                   active_count=SAMPLE.size)
    report = build_report(data, FIT, return_periods=[5.0, 100.0])
    info = report.information_criteria
    assert info["k"] == 3
    assert info["aic"] == pytest.approx(6.0 - 2.0 * FIT.log_likelihood, rel=1e-12)
    assert info["bic"] == pytest.approx(
        3.0 * np.log(SAMPLE.size) - 2.0 * FIT.log_likelihood, rel=1e-12
    )
    payload = report_to_dict(report)
    assert payload["fit"]["distribution"] == "gev"
    assert payload["fit"]["shape"] == pytest.approx(FIT.shape)
    assert any("c = -xi" in warning for warning in payload["warnings"])
    json.dumps(payload, allow_nan=False)


def test_report_for_gev_pwm_labels_likelihood() -> None:
    data = AMSData(values=SAMPLE, name="GEV", imported_count=SAMPLE.size,
                   active_count=SAMPLE.size)
    fit = probability_weighted_moments(SAMPLE)
    report = build_report(data, fit)
    assert report.information_criteria["aic"] is None
    assert report.fit["log_likelihood_at_estimate"] is not None


def test_estimator_dispatch_uses_family() -> None:
    assert estimator_for_fit(FIT) is maximum_likelihood
    from hydro_freq.estimation.gumbel import maximum_likelihood as gumbel_mle
    from hydro_freq.estimation.gumbel import method_of_moments as gumbel_mom

    assert estimator_for_fit(gumbel_mom(SAMPLE)) is gumbel_mom
    assert estimator_for_fit(gumbel_mle(SAMPLE)) is gumbel_mle


def test_cli_gev_json(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "gev.csv"
    path.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    code = main([
        str(path), "--value-column", "flow", "--distribution", "gev",
        "--estimator", "pwm", "--return-periods", "5", "100", "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fit"]["distribution"] == "gev"
    assert payload["fit"]["shape"] == pytest.approx(FIT.shape, abs=0.15)
    assert len(payload["return_periods"]) == 2


def test_validate_return_periods_still_shared() -> None:
    np.testing.assert_array_equal(
        validate_return_periods([1000.0, 5.0]), [1000.0, 5.0]
    )
