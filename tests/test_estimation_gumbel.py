"""Tests for the three Gumbel estimators (stage 3)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import gumbel_r

from hydro_freq.estimation.gumbel import (
    EULER_GAMMA,
    ESTIMATORS,
    fit_gumbel,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def test_euler_gamma_constant() -> None:
    assert EULER_GAMMA == pytest.approx(0.5772156649015329, rel=1e-15)


def test_method_of_moments_matches_independent_formula() -> None:
    fit = method_of_moments(SAMPLE)
    mean = np.sum(SAMPLE) / SAMPLE.size
    s = np.sqrt(np.sum((SAMPLE - mean) ** 2) / (SAMPLE.size - 1))
    scale = s * np.sqrt(6.0) / np.pi
    loc = mean - EULER_GAMMA * scale
    assert fit.method == "mom"
    assert fit.sample_size == SAMPLE.size
    assert fit.loc == pytest.approx(loc, rel=1e-14)
    assert fit.scale == pytest.approx(scale, rel=1e-14)
    assert fit.converged is None
    assert fit.log_likelihood is None


def test_method_of_moments_uses_ddof_one() -> None:
    fit = method_of_moments(SAMPLE)
    ddof0_scale = np.std(SAMPLE, ddof=0) * np.sqrt(6.0) / np.pi
    assert fit.scale != pytest.approx(ddof0_scale, rel=1e-6)


def test_method_of_moments_rejects_constant_sample() -> None:
    with pytest.raises(ValueError, match="non-positive scale"):
        method_of_moments([5.0, 5.0, 5.0])


@pytest.mark.parametrize(
    "sample",
    [
        SAMPLE,
        np.array([10.0, 12.0, 11.0, 13.0, 50.0]),
        gumbel_r.rvs(loc=100.0, scale=15.0, size=25, random_state=2026),
    ],
)
def test_maximum_likelihood_matches_scipy(sample: np.ndarray) -> None:
    fit = maximum_likelihood(sample)
    reference = gumbel_r.fit(sample, method="mle")
    assert fit.method == "mle"
    assert fit.converged is True
    assert fit.optimiser_message is not None
    assert fit.loc == pytest.approx(reference[0], rel=1e-5, abs=1e-6)
    assert fit.scale == pytest.approx(reference[1], rel=1e-5, abs=1e-6)
    assert fit.scale > 0


def test_maximum_likelihood_log_likelihood_is_maximised() -> None:
    fit = maximum_likelihood(SAMPLE)
    mom = method_of_moments(SAMPLE)
    assert fit.log_likelihood is not None
    assert fit.log_likelihood == pytest.approx(
        log_likelihood(SAMPLE, fit.loc, fit.scale), rel=1e-12
    )
    assert fit.log_likelihood >= log_likelihood(SAMPLE, mom.loc, mom.scale) - 1e-12


def test_probability_weighted_moments_matches_independent_formula() -> None:
    fit = probability_weighted_moments(SAMPLE)
    x_sorted = np.sort(SAMPLE)
    n = x_sorted.size
    j = np.arange(n)
    b0 = x_sorted.mean()
    b1 = np.mean((j / (n - 1)) * x_sorted)
    scale = (2.0 * b1 - b0) / np.log(2.0)
    loc = b0 - EULER_GAMMA * scale
    assert fit.method == "pwm"
    assert fit.sample_size == n
    assert fit.loc == pytest.approx(loc, rel=1e-14)
    assert fit.scale == pytest.approx(scale, rel=1e-14)
    assert fit.scale > 0


def test_probability_weighted_moments_rejects_bad_scale() -> None:
    with pytest.raises(ValueError, match="non-positive"):
        probability_weighted_moments([10.0, 10.0, 10.0])


@pytest.mark.parametrize("estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments])
@pytest.mark.parametrize("bad", [[1.0, 2.0], [1.0, np.nan, 3.0], [[1.0, 2.0], [3.0, 4.0]]])
def test_all_estimators_validate_input(estimator: object, bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        estimator(bad)  # type: ignore[operator]


def test_fit_dispatch_and_unknown_estimator() -> None:
    assert set(ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in ESTIMATORS:
        fit = fit_gumbel(SAMPLE, method)
        assert fit.method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_gumbel(SAMPLE, "gev")


def test_mom_overflowing_moments_raise_clear_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(np.array([1e308, 1.2e308, 1.4e308]))


def test_mle_non_finite_optimiser_result_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from hydro_freq.estimation import gumbel

    class Result:
        success = True
        message = "ok"
        x = np.array([0.0, np.nan])
        fun = 1.0

    monkeypatch.setattr(gumbel, "minimize", lambda *a, **k: Result())
    with pytest.raises(RuntimeError, match="non-finite"):
        maximum_likelihood(SAMPLE)
