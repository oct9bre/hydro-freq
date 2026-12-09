"""Tests for the generalized fit contract and distribution dispatch (E1)."""

from __future__ import annotations

import numpy as np

from hydro_freq import distributions
from hydro_freq.data import AMSData
from hydro_freq.estimation.gumbel import method_of_moments
from hydro_freq.estimation.gev import maximum_likelihood
from hydro_freq.report import build_report

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def test_parameter_counts_declared_by_fits() -> None:
    assert method_of_moments(SAMPLE).n_parameters == 2
    assert maximum_likelihood(SAMPLE).n_parameters == 3


def test_gumbel_rvs_stream_preserved() -> None:
    fit = method_of_moments(SAMPLE)
    rng = np.random.default_rng(17)
    expected = fit.loc + fit.scale * np.random.default_rng(17).gumbel(size=20)
    np.testing.assert_array_equal(distributions.rvs(rng, fit, 20), expected)


def test_gev_rvs_stream_preserved() -> None:
    fit = maximum_likelihood(SAMPLE)
    rng = np.random.default_rng(23)
    u = np.random.default_rng(23).uniform(1e-12, 1.0 - 1e-12, size=20)
    expected = np.asarray(distributions.ppf(u, fit.loc, fit.scale, fit.shape))
    np.testing.assert_array_equal(distributions.rvs(rng, fit, 20), expected)


def test_report_uses_declared_parameter_count() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    report = build_report(data, maximum_likelihood(SAMPLE))
    assert report.information_criteria["k"] == 3
    assert method_of_moments(SAMPLE).n_parameters == 2
    # Non-MLE reports omit AIC/BIC, so their information-criteria k is None.
    assert build_report(data, method_of_moments(SAMPLE)).information_criteria["k"] is None


def test_unknown_family_dispatch_is_an_error() -> None:
    class Unknown:
        family = "chi"
        loc = 0.0
        scale = 1.0
        shape = 0.0

    try:
        distributions.rvs(np.random.default_rng(0), Unknown(), 5)
    except ValueError as exc:
        assert "unknown distribution family" in str(exc)
    else:
        raise AssertionError("expected ValueError")
