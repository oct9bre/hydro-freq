"""Tests for KS/AD statistics and bootstrap calibration (stage 6)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import gumbel_r

from hydro_freq import diagnostics
from hydro_freq._bootstrap import BootstrapRefits
from hydro_freq.diagnostics import (
    anderson_darling_statistic,
    bootstrap_gof_pvalue,
    goodness_of_fit,
    kolmogorov_smirnov_statistic,
)
from hydro_freq.estimation.gumbel import GumbelFit, method_of_moments

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
FIT = method_of_moments(SAMPLE)


def test_ks_statistic_matches_independent_formula() -> None:
    x = np.sort(np.array([10.0, 12.0, 15.0]))
    fit = GumbelFit(loc=5.0, scale=2.0, method="mom", sample_size=x.size)
    f = np.array([gumbel_r.cdf(v, loc=5.0, scale=2.0) for v in x])
    n = x.size
    i = np.arange(1, n + 1)
    expected = max(np.max(i / n - f), np.max(f - (i - 1) / n))
    assert kolmogorov_smirnov_statistic(x, fit) == pytest.approx(expected, rel=1e-14)


def test_ad_statistic_matches_independent_formula() -> None:
    x = np.sort(np.array([10.0, 12.0, 15.0, 20.0]))
    fit = GumbelFit(loc=5.0, scale=2.0, method="mom", sample_size=x.size)
    f = np.array([gumbel_r.cdf(v, loc=5.0, scale=2.0) for v in x])
    n = x.size
    i = np.arange(1, n + 1)
    expected = -n - np.sum((2 * i - 1) * (np.log(f) + np.log1p(-f[::-1]))) / n
    assert anderson_darling_statistic(x, fit) == pytest.approx(expected, rel=1e-14)


def test_statistics_are_in_valid_ranges() -> None:
    d = kolmogorov_smirnov_statistic(SAMPLE, FIT)
    a2 = anderson_darling_statistic(SAMPLE, FIT)
    assert 0.0 <= d <= 1.0
    assert a2 > 0.0


def test_statistics_validate_input() -> None:
    for func in (kolmogorov_smirnov_statistic, anderson_darling_statistic):
        with pytest.raises(ValueError):
            func([1.0, np.nan, 3.0], FIT)
        with pytest.raises(ValueError):
            func(SAMPLE, GumbelFit(loc=0.0, scale=-1.0, method="mom", sample_size=3))


def test_bootstrap_pvalue_is_reproducible_and_reports_settings() -> None:
    kwargs = {"n_bootstrap": 200, "random_state": 42}
    first = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="ks", **kwargs)
    second = bootstrap_gof_pvalue(SAMPLE, FIT, statistic="ks", **kwargs)
    assert first == second
    assert first.statistic == "ks"
    assert first.estimator == "mom"
    assert first.n_bootstrap == 200
    assert first.random_state == 42
    assert first.n_successful + first.n_failed + first.n_skipped == 200
    assert 0.0 < first.p_value <= 1.0


def test_bootstrap_pvalue_formula_and_failure_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diagnostics,
        "STATISTICS",
        {"dummy": lambda sample, fit: float(sample[0])},
    )
    observed = 5.0
    values = np.array([observed, 6.0, 7.0])
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    samples = [np.array([float(i), 2.0, 3.0]) for i in range(100)]
    # Replicates 50..99 have sample[0] >= observed (i >= 5).
    refits = [fit] * 100
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=list(zip(samples, refits)), n_failed=10
        ),
    )
    result = bootstrap_gof_pvalue(
        values, fit, statistic="dummy", n_bootstrap=110, random_state=7
    )
    expected = (1.0 + 95) / (1.0 + 100)
    assert result.p_value == pytest.approx(expected, rel=1e-14)
    assert result.statistic_value == observed
    assert result.n_successful == 100
    assert result.n_failed == 10
    assert result.n_skipped == 0
    assert result.n_bootstrap == 110


def test_bootstrap_fails_clearly_on_too_many_failed_replicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(replicates=[], n_failed=100),
    )
    with pytest.raises(RuntimeError, match="bootstrap fits succeeded"):
        bootstrap_gof_pvalue(SAMPLE, fit, n_bootstrap=100, random_state=1)


def test_bootstrap_settings_and_statistic_validation() -> None:
    with pytest.raises(ValueError, match="Unknown statistic"):
        bootstrap_gof_pvalue(SAMPLE, FIT, statistic="bogus", n_bootstrap=100, random_state=0)
    with pytest.raises(ValueError, match="at least 100"):
        bootstrap_gof_pvalue(SAMPLE, FIT, n_bootstrap=10, random_state=0)
    with pytest.raises(TypeError, match="explicit integer seed"):
        bootstrap_gof_pvalue(SAMPLE, FIT, n_bootstrap=100, random_state=None)  # type: ignore[arg-type]


def test_goodness_of_fit_returns_all_statistics() -> None:
    results = goodness_of_fit(SAMPLE, FIT, n_bootstrap=100, random_state=3)
    assert set(results) == {"ks", "anderson_darling", "chi2"}
    for result in results.values():
        assert result.n_bootstrap == 100
        assert result.random_state == 3
        assert result.estimator == "mom"
        assert result.p_value_method == "parametric bootstrap"


def test_bootstrap_works_with_mle_fit() -> None:
    from hydro_freq.estimation.gumbel import maximum_likelihood

    fit = maximum_likelihood(SAMPLE)
    result = bootstrap_gof_pvalue(SAMPLE, fit, n_bootstrap=100, random_state=11)
    assert result.estimator == "mle"
    assert result.n_successful + result.n_failed + result.n_skipped == 100


def test_observed_statistic_is_validated_before_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {"refits": 0}

    def fail_refits(*_args: object, **_kwargs: object) -> BootstrapRefits:
        called["refits"] += 1
        return BootstrapRefits(replicates=[], n_failed=100)

    monkeypatch.setattr(diagnostics, "bootstrap_refits", fail_refits)
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    with pytest.raises(ValueError, match="more than 4 observations"):
        bootstrap_gof_pvalue(
            np.array([1.0, 2.0, 3.0]), fit, statistic="chi2",
            n_bootstrap=100, random_state=1,
        )
    assert called["refits"] == 0


def test_failing_replicate_statistics_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def flaky(values: np.ndarray, fit: GumbelFit) -> float:
        calls["n"] += 1
        if 2 <= calls["n"] <= 6:
            raise ValueError("replicate statistic failed")
        return float(values[0])

    monkeypatch.setattr(diagnostics, "STATISTICS", {"dummy": flaky})
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    samples = [np.array([float(i), 2.0, 3.0]) for i in range(100)]
    refits = [fit] * 100
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=list(zip(samples, refits)), n_failed=2
        ),
    )
    result = bootstrap_gof_pvalue(
        np.array([5.0, 6.0, 7.0]), fit, statistic="dummy",
        n_bootstrap=102, random_state=7,
    )
    assert result.n_successful == 95
    assert result.n_failed == 7
    assert result.n_skipped == 0
    assert result.n_successful + result.n_failed + result.n_skipped == result.n_bootstrap
    assert result.p_value == 1.0


def test_bootstrap_refits_rejects_non_finite_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq import _bootstrap
    from hydro_freq.estimation.gumbel import GumbelFit as Fit

    class BadShapeFit(Fit):
        pass

    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    monkeypatch.setattr(_bootstrap.distributions, "rvs",
                        lambda rng, fit, size: np.ones(size))
    monkeypatch.setattr(
        _bootstrap, "estimator_for_fit",
        lambda f: lambda sample: GumbelFit(
            loc=0.0, scale=1.0, shape=float("nan"), method="mom", sample_size=3
        ),
    )
    result = _bootstrap.bootstrap_refits(fit, 100, 1)
    assert result.replicates == []
    # The early stop aborts once 90% success is unreachable: only the
    # attempted failures are counted as failures, the rest are skipped.
    assert result.n_failed == 11
    assert result.n_skipped == 89
    assert (
        len(result.replicates) + result.n_failed + result.n_skipped == 100
    )


def test_goodness_of_fit_keeps_ks_and_ad_when_chi_square_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small = np.array([10.0, 20.0, 30.0])
    fit = method_of_moments(small)
    refits = [(small.copy(), fit) for _ in range(100)]
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(replicates=refits, n_failed=0),
    )
    results = goodness_of_fit(small, fit, n_bootstrap=100, random_state=3)
    assert set(results) == {"ks", "anderson_darling"}
    assert "chi2" not in results
    for result in results.values():
        assert 0.0 < result.p_value <= 1.0
        assert result.n_successful == 100
        assert result.n_failed == 0
        assert result.n_skipped == 0


def test_bootstrap_gof_propagates_skipped_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = GumbelFit(loc=0.0, scale=1.0, method="mom", sample_size=3)
    samples = [np.array([float(i), 2.0, 3.0]) for i in range(95)]
    monkeypatch.setattr(
        diagnostics,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=[(sample, fit) for sample in samples],
            n_failed=2,
            n_skipped=3,
        ),
    )
    result = bootstrap_gof_pvalue(
        np.array([5.0, 6.0, 7.0]), fit, statistic="ks",
        n_bootstrap=100, random_state=7,
    )
    assert result.n_successful == 95
    assert result.n_failed == 2
    assert result.n_skipped == 3
    assert (
        result.n_successful + result.n_failed + result.n_skipped
        == result.n_bootstrap
    )
