"""Tests for report assembly and JSON-safe output (stage 8)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from hydro_freq.comparison import compare_distributions
from hydro_freq.diagnostics import GOFResult, goodness_of_fit
from hydro_freq.data import AMSData
from hydro_freq.estimation.gumbel import (
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
)
from hydro_freq.report import (
    build_report,
    format_report_polished,
    format_report_text,
    report_to_dict,
)

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
DATA = AMSData(values=SAMPLE, name="Test", units="m3/s", imported_count=8, active_count=8)


def test_mle_report_has_aic_bic_and_maximised_likelihood() -> None:
    fit = maximum_likelihood(SAMPLE)
    report = build_report(DATA, fit)
    info = report.information_criteria
    assert info["log_likelihood"] == pytest.approx(fit.log_likelihood, rel=1e-12)
    assert info["aic"] == pytest.approx(4.0 - 2.0 * fit.log_likelihood, rel=1e-12)
    assert info["bic"] == pytest.approx(
        2.0 * np.log(SAMPLE.size) - 2.0 * fit.log_likelihood, rel=1e-12
    )
    assert report.fit["log_likelihood_at_estimate"] is None
    assert not report.warnings


def test_non_mle_report_labels_likelihood_and_omits_information_criteria() -> None:
    fit = method_of_moments(SAMPLE)
    report = build_report(DATA, fit)
    assert report.information_criteria["aic"] is None
    assert report.information_criteria["bic"] is None
    assert report.fit["log_likelihood"] is None
    assert report.fit["log_likelihood_at_estimate"] == pytest.approx(
        log_likelihood(SAMPLE, fit.loc, fit.scale), rel=1e-12
    )
    assert any("do not maximise" in warning for warning in report.warnings)


def test_report_to_dict_is_json_safe() -> None:
    report = build_report(
        DATA,
        method_of_moments(SAMPLE),
        return_periods=[2.0, 100.0],
        plotting_position_method="cunnane",
    )
    payload = report_to_dict(report)
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["dataset"]["name"] == "Test"
    assert len(decoded["return_periods"]) == 2
    assert len(decoded["plotting_positions"]) == SAMPLE.size
    assert decoded["quantile_intervals"] is None
    assert isinstance(decoded["fit"]["loc"], float)


def test_text_report_contains_core_sections() -> None:
    report = build_report(DATA, method_of_moments(SAMPLE), return_periods=[2.0, 10.0])
    text = format_report_text(report)
    assert "Dataset: Test" in text
    assert "Estimator: mom" in text
    assert "Return periods:" in text
    assert "loc:" in text and "scale:" in text
    assert "Warnings:" in text


def test_polished_report_keeps_caveats_and_full_fingerprint() -> None:
    report = build_report(DATA, method_of_moments(SAMPLE), return_periods=[2.0, 100.0])
    text = format_report_polished(report, "abc123full")
    assert text.startswith("  HYDRO-FREQ — Frequency Analysis")
    assert "Method of Moments" in text
    assert "Quantile (m3/s)" in text
    assert "fingerprint  abc123full" in text
    assert "do not maximise the likelihood" in text
    assert "hydro-freq explain aic" in text
    assert "hydro-freq explain return-period" in text
    assert "reduced_variate" not in text


def test_text_report_shows_chi_square_binning() -> None:
    fit = method_of_moments(SAMPLE)
    diagnostics = goodness_of_fit(SAMPLE, fit, n_bootstrap=100, random_state=3)
    report = build_report(DATA, fit, diagnostics_results=diagnostics)
    text = format_report_text(report)
    assert "chi2: statistic=" in text
    assert "bins=" in text and "df=" in text


def test_exclusion_warning_and_plotting_positions() -> None:
    data = AMSData(
        values=SAMPLE[:5], name="X", imported_count=8, active_count=5,
        inclusion_column="active",
    )
    report = build_report(data, method_of_moments(data.values), plotting_position_method="weibull")
    assert any("excluded by the explicit inclusion column" in w for w in report.warnings)
    assert report.plotting_positions is not None


def test_polished_shape_label_and_zero_shape_display() -> None:
    from hydro_freq.estimation import fit_distribution

    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    gev = fit_distribution(SAMPLE, "gev", "mom")
    gev_text = format_report_polished(build_report(data, gev), "fp")
    assert "Shape (xi)" in gev_text

    gamma = fit_distribution(SAMPLE, "gamma", "mom")
    gamma_text = format_report_polished(build_report(data, gamma), "fp")
    assert "Shape (a)" in gamma_text
    assert "Shape (xi)" not in gamma_text

    lognormal = fit_distribution(SAMPLE, "lognormal", "mom")
    ln_text = format_report_polished(build_report(data, lognormal), "fp")
    assert "Shape (sigma)" in ln_text

    zero_shape = type(gev)(
        loc=40.0, scale=10.0, shape=0.0, method="mom", sample_size=SAMPLE.size
    )
    # Pearson III with zero skewness is the Normal limit; the zero must be shown.
    p3 = fit_distribution(SAMPLE, "pearson3", "mom")
    zero_p3 = type(p3)(
        loc=p3.loc, scale=p3.scale, shape=0.0, method="mom",
        sample_size=p3.sample_size,
    )
    zero_text = format_report_polished(build_report(data, zero_p3), "fp")
    assert "Shape (skewness)" in zero_text
    assert "0" in zero_text
    gumbel = fit_distribution(SAMPLE, "gumbel", "mom")
    gumbel_text = format_report_polished(build_report(data, gumbel), "fp")
    assert "Shape" not in gumbel_text


def test_comparison_fit_failure_metadata_is_surfaced_everywhere() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    fit = method_of_moments(SAMPLE)
    comparison = compare_distributions([5.0] * 10)
    report = build_report(data, fit, distribution_comparison=comparison)

    assert set(report.comparison_failures) == set(comparison["family"])
    assert any("Distribution comparison fit failed" in w for w in report.warnings)
    text = format_report_text(report)
    assert "Comparison fit failures:" in text
    assert "gumbel:" in text
    polished = format_report_polished(report, "fp")
    assert "fit failures:" in polished

    payload = report_to_dict(report)
    assert len(payload["distribution_comparison"]) == len(comparison)
    assert set(payload["distribution_comparison_failures"]) == set(comparison["family"])
    assert "distribution_comparison_failures" in report_to_dict(report)
    json.dumps(payload, allow_nan=False)


def test_comparison_statistic_failure_metadata_is_surfaced_everywhere() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    fit = method_of_moments(SAMPLE)
    comparison = compare_distributions(np.array([10.0, 20.0, 30.0]))
    assert comparison.attrs.get("statistic_failures")
    report = build_report(data, fit, distribution_comparison=comparison)

    failures = report.comparison_statistic_failures
    assert failures
    assert any(
        "could not compute" in w and "chi2_statistic" in w
        for w in report.warnings
    )
    text = format_report_text(report)
    assert "Comparison statistic failures:" in text
    polished = format_report_polished(report, "fp")
    assert "statistic failures:" in polished
    payload = report_to_dict(report)
    assert payload["distribution_comparison_statistic_failures"] == failures
    json.dumps(payload, allow_nan=False)


def _gof(
    statistic: str,
    *,
    n_successful: int,
    n_failed: int,
    n_skipped: int,
    random_state: int = 3,
) -> GOFResult:
    return GOFResult(
        statistic=statistic,
        statistic_value=0.1,
        p_value=0.5,
        estimator="mom",
        n_bootstrap=100,
        n_successful=n_successful,
        n_failed=n_failed,
        n_skipped=n_skipped,
        random_state=random_state,
    )


def test_polished_report_combines_equal_bootstrap_counts() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    fit = method_of_moments(SAMPLE)
    diagnostics = {
        "ks": _gof("ks", n_successful=98, n_failed=2, n_skipped=0),
        "anderson_darling": _gof(
            "anderson_darling", n_successful=98, n_failed=2, n_skipped=0
        ),
        "chi2": _gof("chi2", n_successful=98, n_failed=2, n_skipped=0),
    }
    report = build_report(data, fit, diagnostics_results=diagnostics)
    polished = format_report_polished(report, "fp")
    assert (
        "bootstrap n=100, successful=98, failed=2, skipped=0, seed=3"
        in polished
    )
    assert "KS: n=" not in polished
    assert "skipped=0" in format_report_text(report)
    payload = report_to_dict(report)
    assert payload["diagnostics"]["ks"]["n_skipped"] == 0
    json.dumps(payload, allow_nan=False)


def test_polished_report_shows_per_statistic_bootstrap_counts_when_different() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    fit = method_of_moments(SAMPLE)
    diagnostics = {
        "ks": _gof("ks", n_successful=95, n_failed=2, n_skipped=3),
        "anderson_darling": _gof(
            "anderson_darling", n_successful=96, n_failed=1, n_skipped=3
        ),
        "chi2": _gof("chi2", n_successful=94, n_failed=4, n_skipped=2),
    }
    report = build_report(data, fit, diagnostics_results=diagnostics)
    polished = format_report_polished(report, "fp")
    assert "KS: n=100, successful=95, failed=2, skipped=3, seed=3" in polished
    assert (
        "Anderson-Darling: n=100, successful=96, failed=1, skipped=3, seed=3"
        in polished
    )
    assert "Chi-square: n=100, successful=94, failed=4, skipped=2, seed=3" in polished
