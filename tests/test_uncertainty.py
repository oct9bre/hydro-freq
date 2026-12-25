"""Tests for bootstrap percentile confidence intervals (stage 7)."""

from __future__ import annotations

import numpy as np
import pytest

from hydro_freq import uncertainty
from hydro_freq._bootstrap import BootstrapRefits
from hydro_freq.analysis import DEFAULT_RETURN_PERIODS
from hydro_freq.estimation.gumbel import GumbelFit, method_of_moments
from hydro_freq.uncertainty import (
    METHOD_LABEL,
    bootstrap_quantile_intervals,
)

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
FIT = method_of_moments(SAMPLE)


def test_interval_structure_and_ordering() -> None:
    result = bootstrap_quantile_intervals(
        FIT, [2.0, 10.0, 100.0], confidence_level=0.9,
        n_bootstrap=200, random_state=5,
    )
    np.testing.assert_allclose(result.return_periods, [2.0, 10.0, 100.0])
    assert result.lower.shape == result.upper.shape == (3,)
    assert np.all(result.lower <= result.upper)
    assert np.all(np.isfinite(result.lower)) and np.all(np.isfinite(result.upper))
    assert result.confidence_level == 0.9
    assert result.estimator == "mom"
    assert result.method_label == METHOD_LABEL
    assert result.n_successful + result.n_failed + result.n_skipped == 200
    assert result.random_state == 5


def test_intervals_are_reproducible() -> None:
    kwargs = {"n_bootstrap": 200, "random_state": 123}
    first = bootstrap_quantile_intervals(FIT, **kwargs)
    second = bootstrap_quantile_intervals(FIT, **kwargs)
    np.testing.assert_array_equal(first.lower, second.lower)
    np.testing.assert_array_equal(first.upper, second.upper)
    assert first.n_successful == second.n_successful


def test_intervals_widen_for_longer_return_periods() -> None:
    result = bootstrap_quantile_intervals(FIT, n_bootstrap=300, random_state=9)
    widths = result.upper - result.lower
    np.testing.assert_allclose(result.return_periods, DEFAULT_RETURN_PERIODS)
    assert np.all(np.diff(widths) >= 0.0)


def test_higher_confidence_gives_wider_intervals() -> None:
    low = bootstrap_quantile_intervals(
        FIT, [10.0, 100.0], confidence_level=0.8, n_bootstrap=200, random_state=2
    )
    high = bootstrap_quantile_intervals(
        FIT, [10.0, 100.0], confidence_level=0.99, n_bootstrap=200, random_state=2
    )
    assert np.all(high.lower <= low.lower)
    assert np.all(high.upper >= low.upper)


@pytest.mark.parametrize(
    "bad", [0.0, 1.0, -0.1, 1.1, np.nan, np.inf, [0.9, 0.95]]
)
def test_confidence_level_validation(bad: object) -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        bootstrap_quantile_intervals(FIT, confidence_level=bad, n_bootstrap=100, random_state=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [[1.0, 2.0], [2.0, np.nan], []])
def test_return_period_validation(bad: object) -> None:
    with pytest.raises(ValueError):
        bootstrap_quantile_intervals(FIT, bad, n_bootstrap=100, random_state=0)  # type: ignore[arg-type]


def test_percentile_formula_with_controlled_refits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = GumbelFit(loc=10.0, scale=2.0, method="mom", sample_size=3)
    locations = [8.0, 9.0, 10.0, 11.0, 12.0] + [12.0] * 95
    refits = [
        GumbelFit(loc=loc, scale=1.0, method="mom", sample_size=3)
        for loc in locations
    ]
    monkeypatch.setattr(
        uncertainty,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=[
                (np.array([loc, loc + 1.0, loc + 2.0]), f)
                for loc, f in zip(locations, refits)
            ],
            n_failed=0,
        ),
    )
    result = bootstrap_quantile_intervals(
        fit, [2.0], confidence_level=0.5, n_bootstrap=100, random_state=1
    )
    y = -np.log(np.log(2.0))
    quantiles = np.asarray(locations) + y
    assert result.lower[0] == pytest.approx(np.quantile(quantiles, 0.25))
    assert result.upper[0] == pytest.approx(np.quantile(quantiles, 0.75))
    assert result.point_estimates[0] == pytest.approx(10.0 + 2.0 * y)
    assert result.n_successful == 100
    assert result.n_failed == 0
    assert result.n_skipped == 0


def test_insufficient_successful_fits_fail_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        uncertainty,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(replicates=[], n_failed=100),
    )
    with pytest.raises(RuntimeError, match="bootstrap fits succeeded"):
        bootstrap_quantile_intervals(FIT, n_bootstrap=100, random_state=0)


def test_non_finite_replicate_quantiles_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq import distributions

    fit = GumbelFit(loc=10.0, scale=2.0, method="mom", sample_size=3)
    refits = [GumbelFit(loc=10.0, scale=2.0, method="mom", sample_size=3)] * 100
    monkeypatch.setattr(
        uncertainty,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=[(np.array([1.0, 2.0, 3.0]), f) for f in refits],
            n_failed=2,
        ),
    )
    original = distributions.quantiles
    calls = {"n": 0}

    def flaky(q: object, f: object) -> np.ndarray:
        calls["n"] += 1
        if 2 <= calls["n"] <= 6:
            return np.array([np.nan])
        return original(q, f)

    monkeypatch.setattr(distributions, "quantiles", flaky)
    result = bootstrap_quantile_intervals(
        fit, [2.0], n_bootstrap=102, random_state=1
    )
    assert result.n_successful == 95
    assert result.n_failed == 7
    assert result.n_skipped == 0
    assert result.n_successful + result.n_failed + result.n_skipped == result.n_bootstrap


def test_bootstrap_intervals_propagate_skipped_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = GumbelFit(loc=10.0, scale=2.0, method="mom", sample_size=3)
    refits = [
        GumbelFit(loc=10.0 + 0.01 * i, scale=2.0, method="mom", sample_size=3)
        for i in range(95)
    ]
    monkeypatch.setattr(
        uncertainty,
        "bootstrap_refits",
        lambda *_args, **_kwargs: BootstrapRefits(
            replicates=[
                (np.array([10.0, 11.0, 12.0]), refit) for refit in refits
            ],
            n_failed=2,
            n_skipped=3,
        ),
    )
    result = bootstrap_quantile_intervals(
        fit, [2.0], n_bootstrap=100, random_state=1
    )
    assert result.n_successful == 95
    assert result.n_failed == 2
    assert result.n_skipped == 3
    assert (
        result.n_successful + result.n_failed + result.n_skipped
        == result.n_bootstrap
    )
