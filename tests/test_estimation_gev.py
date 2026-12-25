"""Tests for the three GEV estimators (stage GS2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import genextreme, gumbel_r

from hydro_freq.estimation.gev import (
    GEV_ESTIMATORS,
    GEVFit,
    GUMBEL_SKEW,
    PWM_SHAPE_BOUNDS,
    _population_skewness,
    _support_contains_sample,
    fit_gev,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)
from hydro_freq.distributions.gev import cdf, ppf


def _sample(xi: float, n: int = 20000) -> np.ndarray:
    return genextreme.rvs(-xi, loc=50.0, scale=12.0, size=n, random_state=27)


@pytest.mark.parametrize("xi", [-0.2, 0.1, 0.25])
def test_pwm_recovers_parameters_from_large_sample(xi: float) -> None:
    sample = _sample(xi)
    fit = probability_weighted_moments(sample)
    assert fit.method == "pwm"
    assert fit.family == "gev"
    assert fit.shape == pytest.approx(xi, abs=0.05)
    assert fit.loc == pytest.approx(50.0, abs=2.0)
    assert fit.scale == pytest.approx(12.0, rel=0.08)


@pytest.mark.parametrize("xi", [-0.15, 0.15])
def test_mom_recovers_parameters_from_large_sample(xi: float) -> None:
    sample = _sample(xi)
    fit = method_of_moments(sample)
    assert fit.method == "mom"
    assert fit.shape == pytest.approx(xi, abs=0.08)
    assert fit.loc == pytest.approx(50.0, abs=3.0)
    assert fit.scale == pytest.approx(12.0, rel=0.12)


def test_mle_recovers_parameters_and_converges() -> None:
    sample = _sample(0.2)
    fit = maximum_likelihood(sample)
    reference = genextreme.fit(sample)
    assert fit.method == "mle"
    assert fit.converged is True
    assert fit.optimiser_message is not None
    assert fit.shape == pytest.approx(-reference[0], abs=0.05)
    assert fit.loc == pytest.approx(reference[1], abs=2.0)
    assert fit.scale == pytest.approx(reference[2], rel=0.08)


def test_mle_log_likelihood_matches_scipy_logpdf() -> None:
    x = _sample(0.15, n=500)
    fit = maximum_likelihood(x)
    expected = float(
        genextreme.logpdf(x, -fit.shape, loc=fit.loc, scale=fit.scale).sum()
    )
    assert fit.log_likelihood is not None
    assert fit.log_likelihood == pytest.approx(expected, rel=1e-8, abs=1e-6)
    assert log_likelihood(x, fit.loc, fit.scale, fit.shape) == pytest.approx(
        expected, rel=1e-8, abs=1e-6
    )


def test_log_likelihood_rejects_infeasible_parameters() -> None:
    x = np.array([10.0, 12.0, 15.0])
    assert log_likelihood(x, 20.0, 1.0, 0.2) == -np.inf


def test_zero_shape_matches_gumbel_pwm_on_gumbel_sample() -> None:
    x = gumbel_r.rvs(loc=50.0, scale=12.0, size=50000, random_state=3)
    gev_fit = probability_weighted_moments(x)
    from hydro_freq.estimation.gumbel import probability_weighted_moments as gumbel_pwm

    gumbel_fit = gumbel_pwm(x)
    assert gev_fit.shape == pytest.approx(0.0, abs=0.02)
    assert gev_fit.loc == pytest.approx(gumbel_fit.loc, abs=1.0)
    assert gev_fit.scale == pytest.approx(gumbel_fit.scale, rel=0.05)


def test_quantiles_from_fit_are_ordered() -> None:
    fit = maximum_likelihood(np.array([32.5, 71.9, 104.4, 136.6, 91.6, 59.3, 83.0, 45.2]))
    q = np.array([0.5, 0.8, 0.9, 0.95, 0.98, 0.99])
    values = ppf(q, fit.loc, fit.scale, fit.shape)
    assert np.all(np.diff(values) >= 0)
    np.testing.assert_allclose(cdf(values, fit.loc, fit.scale, fit.shape), q, rtol=1e-8)


@pytest.mark.parametrize("estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments])
@pytest.mark.parametrize("bad", [[1.0, 2.0], [1.0, np.nan, 3.0], [[1.0, 2.0], [3.0, 4.0]]])
def test_all_gev_estimators_validate_input(estimator: object, bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        estimator(bad)  # type: ignore[operator]


def test_fit_gev_dispatch_and_unknown() -> None:
    x = _sample(0.1, n=200)
    assert set(GEV_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in GEV_ESTIMATORS:
        assert fit_gev(x, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_gev(x, "gumbel")


def test_gev_fit_family() -> None:
    fit = GEVFit(loc=0.0, scale=1.0, shape=0.2, method="mle", sample_size=3)
    assert fit.family == "gev"


def test_gumbel_population_skewness_is_the_exact_constant() -> None:
    from scipy.special import zeta

    expected = 12.0 * np.sqrt(6.0) * zeta(3.0) / np.pi**3
    assert GUMBEL_SKEW == pytest.approx(expected, rel=1e-14)
    assert _population_skewness(0.0) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("xi", [-0.049, -1e-6, 1e-6, 0.049, 0.05, 0.1])
def test_population_skewness_is_finite_and_continuous_near_zero(xi: float) -> None:
    value = _population_skewness(xi)
    assert np.isfinite(value)
    if abs(xi) < 1e-5:
        assert value == pytest.approx(GUMBEL_SKEW, abs=1e-4)


def test_population_skewness_is_smooth_through_the_gumbel_limit() -> None:
    for xi in (-1e-4, -1e-6, 1e-6, 1e-4):
        value = _population_skewness(xi)
        assert np.isfinite(value)
        assert abs(value - GUMBEL_SKEW) < 10.0 * abs(xi)
        assert (value - GUMBEL_SKEW) * np.sign(xi) > 0.0
    plus = (_population_skewness(1e-6) - GUMBEL_SKEW) / 1e-6
    minus = (_population_skewness(-1e-6) - GUMBEL_SKEW) / -1e-6
    assert plus == pytest.approx(minus, rel=1e-3)


@pytest.mark.parametrize("xi", [-0.05, 0.05])
def test_population_skewness_matches_direct_formula_on_both_sides(xi: float) -> None:
    from scipy.special import gamma

    g1 = float(gamma(1.0 - xi))
    g2 = float(gamma(1.0 - 2.0 * xi))
    g3 = float(gamma(1.0 - 3.0 * xi))
    direct = np.sign(xi) * (g3 - 3.0 * g1 * g2 + 2.0 * g1**3) / (g2 - g1**2) ** 1.5
    assert _population_skewness(xi) == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize(
    "estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments]
)
def test_degenerate_sample_is_rejected(estimator: object) -> None:
    with pytest.raises((ValueError, RuntimeError)):
        estimator([5.0] * 10)  # type: ignore[operator]


def test_pwm_rejects_l_skewness_outside_the_valid_range() -> None:
    x = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1000.0])
    assert PWM_SHAPE_BOUNDS == (-0.9, 1.0)
    with pytest.raises(ValueError, match="L-moments require xi < 1"):
        probability_weighted_moments(x)
    with pytest.raises((ValueError, RuntimeError)):
        maximum_likelihood(x)


def test_sample_support_is_checked_in_both_tail_directions() -> None:
    # xi > 0 has a lower bound loc - scale/xi; xi < 0 has an upper bound loc + scale/(-xi).
    assert _support_contains_sample(np.array([3.5, 4.0]), 5.0, 1.0, 0.5)
    assert not _support_contains_sample(np.array([3.0]), 5.0, 1.0, 0.5)
    assert _support_contains_sample(np.array([5.0, 6.0]), 5.0, 1.0, -0.5)
    assert not _support_contains_sample(np.array([7.0]), 5.0, 1.0, -0.5)


def test_gev_mom_overflowing_moments_raise_clear_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(np.array([1e308, 1.2e308, 1.4e308]))


def test_gev_mle_uses_deterministic_fallback_when_pwm_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq.estimation import gev as gev_module

    def fail_pwm(_values: object) -> object:
        raise ValueError("forced PWM failure")

    monkeypatch.setattr(gev_module, "probability_weighted_moments", fail_pwm)
    sample = np.array([32.5, 29.1, 71.9, 37.3, 34.5, 85.9, 44.3, 104.4, 73.6, 68.5])
    first = maximum_likelihood(sample)
    second = maximum_likelihood(sample)
    assert first == second
    assert first.method == "mle"
    assert first.converged is True
    assert np.isfinite(first.loc) and np.isfinite(first.scale) and np.isfinite(first.shape)
    assert first.scale > 0
    assert first.log_likelihood is not None and np.isfinite(first.log_likelihood)
    assert _support_contains_sample(sample, first.loc, first.scale, first.shape)


def test_gev_mle_raises_clear_error_when_all_starts_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq.estimation import gev as gev_module

    class Failed:
        success = False
        message = "did not converge"
        x = np.array([0.0, 0.0, 0.0])
        fun = 1e100

    monkeypatch.setattr(gev_module, "minimize", lambda *a, **k: Failed())
    with pytest.raises(RuntimeError, match="GEV MLE failed"):
        maximum_likelihood(np.array([10.0, 12.0, 15.0, 18.0, 22.0, 30.0]))
