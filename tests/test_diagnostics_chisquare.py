"""Tests for chi-square goodness-of-fit with explicit equal-probability bins."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from hydro_freq import diagnostics
from hydro_freq._bootstrap import BootstrapRefits
from hydro_freq.comparison import compare_distributions
from hydro_freq.diagnostics import (
    bootstrap_gof_pvalue,
    chi_square_bins,
    chi_square_statistic,
    goodness_of_fit,
    resolve_n_bins,
)
from hydro_freq.distributions import available_families, ppf
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.gumbel import GumbelFit, method_of_moments
from hydro_freq.selection import model_selection_report

SAMPLE = np.array([10.0 + 0.35 * i + 3.0 * np.sin(i) for i in range(60)])
FIT = method_of_moments(SAMPLE)


def test_bins_are_equal_probability_and_report_degrees_of_freedom() -> None:
    bins = chi_square_bins(SAMPLE, FIT)
    assert bins.n_bins == 10
    assert bins.degrees_of_freedom == 10 - 1 - FIT.n_parameters
    assert bins.expected_count_per_bin == pytest.approx(SAMPLE.size / 10)
    np.testing.assert_array_equal(bins.expected, np.full(10, SAMPLE.size / 10))
    assert bins.observed.sum() == SAMPLE.size
    assert not bins.low_expected_count
    expected_edges = ppf(
        np.arange(1, 10) / 10, FIT.loc, FIT.scale, FIT.shape, family="gumbel"
    )
    np.testing.assert_allclose(bins.edges, expected_edges)


def test_statistic_matches_scipy_chisquare() -> None:
    bins = chi_square_bins(SAMPLE, FIT)
    expected = chisquare(bins.observed, bins.expected).statistic
    assert chi_square_statistic(SAMPLE, FIT) == pytest.approx(expected, rel=1e-14)
    assert chi_square_statistic(SAMPLE, FIT, n_bins=5) == pytest.approx(
        chisquare(
            chi_square_bins(SAMPLE, FIT, n_bins=5).observed,
            chi_square_bins(SAMPLE, FIT, n_bins=5).expected,
        ).statistic,
        rel=1e-14,
    )


def test_value_on_an_edge_goes_to_the_bin_on_its_right() -> None:
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=8)
    k = resolve_n_bins(8, fit.n_parameters, None)
    edge = float(ppf(1.0 / k, fit.loc, fit.scale, family="gumbel"))
    base = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    with_edge = base.copy()
    with_edge[0] = edge
    base_bins = chi_square_bins(base, fit)
    index = int(np.searchsorted(base_bins.edges, edge, side="right"))
    assert index == 1
    # The replaced value 0.1 leaves bin 2; the edge value enters bin 1 (its right).
    expected = base_bins.observed.copy()
    expected[2] -= 1
    expected[index] += 1
    np.testing.assert_array_equal(chi_square_bins(with_edge, fit).observed, expected)


def test_small_sample_uses_fewer_bins_and_flags_small_expected_counts() -> None:
    small = SAMPLE[:8]
    fit = method_of_moments(small)
    bins = chi_square_bins(small, fit)
    assert bins.n_bins == 7
    assert bins.degrees_of_freedom == 7 - 1 - fit.n_parameters
    assert bins.expected_count_per_bin == pytest.approx(8 / 7)
    assert bins.low_expected_count


@pytest.mark.parametrize(
    "n_bins, message",
    [
        (1, "at least 2"),
        (0, "at least 2"),
        (60, "smaller than the sample size"),
        (2, "degrees of freedom"),
        ("4", "integer or None"),
        (True, "integer or None"),
    ],
)
def test_explicit_bin_settings_are_validated(n_bins: object, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        chi_square_bins(SAMPLE, FIT, n_bins=n_bins)  # type: ignore[arg-type]


def test_too_few_observations_for_a_parameterisation() -> None:
    tiny = np.array([1.0, 2.0, 3.0])
    fit = method_of_moments(tiny)
    with pytest.raises(ValueError, match="more than 4 observations"):
        chi_square_bins(tiny, fit)


def test_non_finite_edges_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        diagnostics.distributions,
        "ppf",
        lambda *_args, **_kwargs: np.array([np.nan, np.nan]),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        chi_square_bins(SAMPLE, FIT, n_bins=4)


@pytest.mark.parametrize(
    "bad_values", [[1.0, np.nan, 3.0], [1.0, 2.0, np.inf, 4.0]]
)
def test_invalid_observations_rejected(bad_values: list[float]) -> None:
    with pytest.raises(ValueError):
        chi_square_statistic(bad_values, FIT)


def test_negative_scale_rejected() -> None:
    bad = GumbelFit(loc=0.0, scale=-1.0, method="mom", sample_size=8)
    with pytest.raises(ValueError):
        chi_square_statistic(SAMPLE, bad)


def test_bootstrap_pvalue_is_reproducible_and_reports_binning() -> None:
    kwargs = {"n_bins": 5, "n_bootstrap": 100, "random_state": 7}
    first = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="chi2", **kwargs)
    second = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="chi2", **kwargs)
    assert first == second
    assert first.statistic == "chi2"
    assert first.estimator == "mom"
    assert first.n_bins == 5
    assert first.degrees_of_freedom == 5 - 1 - FIT.n_parameters
    assert first.expected_count_per_bin == pytest.approx(SAMPLE.size / 5)
    assert first.p_value_method == "parametric bootstrap"
    assert first.n_successful + first.n_failed + first.n_skipped == 100
    assert 0.0 < first.p_value <= 1.0


def test_bootstrap_formula_and_n_bins_pass_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int | None] = []

    def statistic(values: np.ndarray, fit: GumbelFit, *, n_bins: int | None) -> float:
        seen.append(n_bins)
        return float(values[0])

    monkeypatch.setitem(diagnostics.STATISTICS, "chi2", statistic)
    refits = [FIT] * 100
    samples = [np.array([float(i), 2.0, 3.0]) for i in range(100)]
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=list(zip(samples, refits)), n_failed=10
        ),
    )
    result = bootstrap_gof_pvalue(
        np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        FIT,
        statistic="chi2",
        n_bins=4,
        n_bootstrap=110,
        random_state=7,
    )
    assert result.p_value == pytest.approx((1.0 + 95) / 101.0, rel=1e-14)
    assert result.n_successful == 100
    assert result.n_failed == 10
    assert result.n_skipped == 0
    assert seen == [4] * 101


@pytest.mark.parametrize("family", available_families())
def test_all_families_have_a_valid_chi_square_statistic(family: str) -> None:
    fit = fit_distribution(SAMPLE, family, "mle")
    bins = chi_square_bins(SAMPLE, fit)
    assert bins.n_bins >= 2
    assert bins.degrees_of_freedom >= 1
    np.testing.assert_array_equal(bins.expected, np.full(bins.n_bins, SAMPLE.size / bins.n_bins))
    assert np.isfinite(chi_square_statistic(SAMPLE, fit))


def test_comparison_and_selection_include_chi2() -> None:
    table = compare_distributions(SAMPLE)
    assert np.isfinite(table["chi2_statistic"]).all()
    assert (table["chi2_df"] >= 1).all()
    selection = model_selection_report(
        SAMPLE, n_bootstrap=100, random_state=3, n_bins=5
    )
    for column in (
        "chi2_statistic", "chi2_p_value", "chi2_df", "chi2_n_bins",
        "chi2_low_expected_count",
    ):
        assert column in selection.rows.columns
    available = selection.rows[selection.rows["chi2_n_bins"].notna()]
    assert not available.empty
    assert (available["chi2_n_bins"] == 5).all()
    assert selection.settings["n_bins"] == 5
