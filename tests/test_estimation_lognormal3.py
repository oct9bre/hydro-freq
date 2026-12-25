"""Tests for the three-parameter Log-Normal estimators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import lognorm

from hydro_freq.analysis import return_period_table
from hydro_freq.distributions import ppf
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.lognormal3 import (
    LOGNORMAL3_ESTIMATORS,
    Lognormal3Fit,
    fit_lognormal3,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)

SAMPLE = np.array([12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0])


def _sample() -> np.ndarray:
    from hydro_freq.distributions.lognormal3 import rvs

    return rvs(0.5, 5.0, 40.0, 50000, np.random.default_rng(23))


def test_mle_and_pwm_recover_parameters() -> None:
    x = _sample()
    for fit in (maximum_likelihood(x), probability_weighted_moments(x)):
        assert fit.loc == pytest.approx(5.0, abs=0.5)
        assert fit.scale == pytest.approx(40.0, rel=0.05)
        assert fit.shape == pytest.approx(0.5, rel=0.05)
    assert maximum_likelihood(x).converged is True


def test_mom_recovers_parameters() -> None:
    fit = method_of_moments(_sample())
    assert fit.loc == pytest.approx(5.0, abs=3.0)
    assert fit.scale == pytest.approx(40.0, rel=0.08)
    assert fit.shape == pytest.approx(0.5, rel=0.08)


def test_log_likelihood_matches_scipy() -> None:
    x = _sample()
    expected = float(np.sum(lognorm.logpdf(x, 0.5, loc=5.0, scale=40.0)))
    assert log_likelihood(x, 5.0, 40.0, 0.5) == pytest.approx(expected, rel=1e-12)
    fit = maximum_likelihood(x)
    assert fit.log_likelihood == pytest.approx(
        log_likelihood(x, fit.loc, fit.scale, fit.shape), rel=1e-10
    )


@pytest.mark.parametrize("bad", [[1.0, np.nan, 3.0], [1.0, 2.0]])
def test_invalid_observations_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        maximum_likelihood(bad)


def test_fit_dispatch_and_contract() -> None:
    assert set(LOGNORMAL3_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in LOGNORMAL3_ESTIMATORS:
        assert fit_lognormal3(SAMPLE, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_lognormal3(SAMPLE, "gamma")
    fit = Lognormal3Fit(loc=0.0, scale=1.0, shape=0.5, method="mom", sample_size=3)
    assert fit.family == "lognormal3" and fit.n_parameters == 3


def test_return_period_quantiles_match_distribution() -> None:
    fit = fit_distribution(SAMPLE, "lognormal3", "mle")
    table = return_period_table(fit, [2, 10, 100])
    q = 1.0 - 1.0 / table["return_period_years"].to_numpy()
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        ppf(q, fit.loc, fit.scale, fit.shape, family="lognormal3"),
    )


def test_lognormal3_mle_falls_back_when_mom_start_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq.estimation import lognormal3

    def fail_mom(_values: object) -> object:
        raise ValueError("forced MoM failure")

    monkeypatch.setattr(lognormal3, "method_of_moments", fail_mom)
    fit = maximum_likelihood(SAMPLE)
    assert fit.method == "mle"
    assert fit.converged is True
    assert np.isfinite([fit.loc, fit.scale, fit.shape]).all()
    assert fit.loc < float(np.min(SAMPLE))
    assert fit.log_likelihood is not None and np.isfinite(fit.log_likelihood)


def test_lognormal3_mle_validates_optimiser_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydro_freq.estimation import lognormal3

    def fail_mom(_values: object) -> object:
        raise ValueError("no MoM start")

    class NonFinite:
        success = True
        message = "ok"
        x = np.array([0.0, np.inf, 0.0])
        fun = 1.0

    monkeypatch.setattr(lognormal3, "method_of_moments", fail_mom)
    monkeypatch.setattr(lognormal3, "minimize", lambda *a, **k: NonFinite())
    with pytest.raises(RuntimeError, match="Log-Normal 3P MLE failed"):
        maximum_likelihood(SAMPLE)


def test_lognormal3_overflowing_moments_raise_clear_error() -> None:
    sample = np.array([1e308, 1.2e308, 1.4e308])
    with pytest.raises(ValueError, match="non-finite"):
        method_of_moments(sample)
    with pytest.raises(ValueError, match="non-positive|non-finite|L2 moment"):
        probability_weighted_moments(np.array([-1e308, 1e308, 1.7e308]))
