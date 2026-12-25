"""Tests for the three base-10 Log-Pearson III estimators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearson3

from hydro_freq.analysis import return_period_table
from hydro_freq.distributions import ppf
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.logpearson3 import (
    LOGPEARSON3_ESTIMATORS,
    LogPearson3Fit,
    fit_logpearson3,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)

SAMPLE = np.array([12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0])


def _sample(shape: float = 0.5) -> np.ndarray:
    y = pearson3.rvs(shape, loc=1.0, scale=0.25, size=50000, random_state=19)
    return 10.0**y


def _expected_loglik(x: np.ndarray, loc: float, scale: float, shape: float) -> float:
    logs = np.log10(x)
    return float(
        np.sum(pearson3.logpdf(logs, shape, loc=loc, scale=scale))
        - x.size * np.log(np.log(10.0))
        - np.sum(np.log(x))
    )


@pytest.mark.parametrize("shape", [-0.5, 0.5, 1.0])
@pytest.mark.parametrize(
    "estimator", [method_of_moments, maximum_likelihood, probability_weighted_moments]
)
def test_estimators_recover_log_space_parameters(shape: float, estimator: object) -> None:
    x = _sample(shape)
    fit = estimator(x)  # type: ignore[operator]
    assert fit.family == "logpearson3"
    assert fit.n_parameters == 3
    assert fit.loc == pytest.approx(1.0, abs=0.05)
    assert fit.scale == pytest.approx(0.25, rel=0.15)
    assert fit.shape == pytest.approx(shape, abs=0.15)


def test_log_likelihood_matches_scipy_with_jacobian() -> None:
    x = _sample(0.4)
    expected = _expected_loglik(x, 1.0, 0.25, 0.4)
    assert log_likelihood(x, 1.0, 0.25, 0.4) == pytest.approx(expected, rel=1e-12)
    fit = maximum_likelihood(x)
    assert fit.log_likelihood == pytest.approx(
        _expected_loglik(x, fit.loc, fit.scale, fit.shape), rel=1e-10
    )


@pytest.mark.parametrize("bad", [[1.0, 0.0, 3.0], [-1.0, 2.0, 3.0]])
def test_non_positive_observations_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        maximum_likelihood(bad)


def test_fit_dispatch_and_contract() -> None:
    assert set(LOGPEARSON3_ESTIMATORS) == {"mom", "mle", "pwm"}
    for method in LOGPEARSON3_ESTIMATORS:
        assert fit_logpearson3(SAMPLE, method).method == method
    with pytest.raises(ValueError, match="Unknown estimator"):
        fit_logpearson3(SAMPLE, "gev")
    fit = LogPearson3Fit(loc=1.0, scale=0.2, shape=0.5, method="mom", sample_size=3)
    assert fit.family == "logpearson3" and fit.n_parameters == 3


def test_return_period_quantiles_match_distribution() -> None:
    fit = fit_distribution(SAMPLE, "logpearson3", "mom")
    table = return_period_table(fit, [2, 10, 100])
    q = 1.0 - 1.0 / table["return_period_years"].to_numpy()
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        ppf(q, fit.loc, fit.scale, fit.shape, family="logpearson3"),
    )


def test_logpearson3_wrapper_rejects_invalid_estimator_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from hydro_freq.estimation import logpearson3

    bad_fits = [
        SimpleNamespace(
            loc=0.0, scale=float("nan"), shape=0.5,
            method="mom", sample_size=3, converged=None, optimiser_message=None,
        ),
        SimpleNamespace(
            loc=0.0, scale=1.0, shape=float("inf"),
            method="mom", sample_size=3, converged=None, optimiser_message=None,
        ),
        SimpleNamespace(
            loc=10.0, scale=1.0, shape=0.5,
            method="mom", sample_size=3, converged=None, optimiser_message=None,
        ),
    ]
    for bad in bad_fits[:2]:
        monkeypatch.setattr(
            logpearson3.pearson3_estimation,
            "method_of_moments",
            lambda values, bad=bad: bad,
        )
        with pytest.raises(ValueError):
            logpearson3.method_of_moments([10.0, 20.0, 30.0])

    # A valid-looking fit whose Pearson III support excludes the log sample
    # must still be rejected after the wrapper evaluates the likelihood.
    monkeypatch.setattr(
        logpearson3.pearson3_estimation,
        "method_of_moments",
        lambda values: bad_fits[2],
    )
    with pytest.raises(ValueError, match="support"):
        logpearson3.method_of_moments([10.0, 20.0, 30.0])
