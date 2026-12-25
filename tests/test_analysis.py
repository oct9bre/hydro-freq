"""Tests for return-period tables and observed-value probabilities (stage 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hydro_freq import analysis, distributions
from hydro_freq.analysis import (
    DEFAULT_RETURN_PERIODS,
    RETURN_PERIOD_COLUMNS,
    non_exceedance_probability,
    observed_value_probabilities,
    reduced_variates,
    return_period_table,
    validate_return_periods,
)
from hydro_freq.distributions.gumbel import ppf
from hydro_freq.estimation.gev import GEVFit
from hydro_freq.estimation.gumbel import method_of_moments

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
FIT = method_of_moments(SAMPLE)
PERIODS = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


@pytest.mark.parametrize(
    ("period", "expected"),
    [(2.0, 0.5), (5.0, 0.8), (10.0, 0.9), (100.0, 0.99)],
)
def test_non_exceedance_probability(period: float, expected: float) -> None:
    assert non_exceedance_probability(period) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("bad", [0.0, 1.0, -2.0, np.nan, np.inf, [2.0, 5.0]])
def test_non_exceedance_probability_rejects_bad_input(bad: object) -> None:
    with pytest.raises(ValueError):
        non_exceedance_probability(bad)  # type: ignore[arg-type]


def test_return_period_table_defaults_and_columns() -> None:
    table = return_period_table(FIT)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == list(RETURN_PERIOD_COLUMNS)
    np.testing.assert_allclose(
        table["return_period_years"].to_numpy(), DEFAULT_RETURN_PERIODS
    )
    np.testing.assert_allclose(
        table["non_exceedance_probability"].to_numpy(),
        1.0 - 1.0 / np.asarray(DEFAULT_RETURN_PERIODS),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        table["quantile"].to_numpy(),
        ppf(1.0 - 1.0 / np.asarray(DEFAULT_RETURN_PERIODS), FIT.loc, FIT.scale),
        rtol=1e-12,
    )


def test_return_period_table_reduced_variate_and_formula() -> None:
    table = return_period_table(FIT, PERIODS)
    y = -np.log(-np.log(1.0 - 1.0 / np.asarray(PERIODS)))
    np.testing.assert_allclose(table["reduced_variate"].to_numpy(), y, rtol=1e-12)
    np.testing.assert_allclose(
        table["quantile"].to_numpy(), FIT.loc + FIT.scale * y, rtol=1e-12
    )


def test_return_period_table_is_sorted_and_monotonic() -> None:
    table = return_period_table(FIT, [100.0, 2.0, 10.0, 5.0])
    np.testing.assert_allclose(
        table["return_period_years"].to_numpy(), [2.0, 5.0, 10.0, 100.0]
    )
    quantiles = table["quantile"].to_numpy()
    assert np.all(np.diff(quantiles) >= 0.0)


def test_return_period_table_accepts_scalar_and_large_periods() -> None:
    table = return_period_table(FIT, 10.0)
    assert len(table) == 1
    assert table.loc[0, "return_period_years"] == 10.0
    large = return_period_table(FIT, [100.0, 1e6, 1e12])
    assert np.all(np.diff(large["quantile"].to_numpy()) >= 0.0)
    assert np.isfinite(large["quantile"].to_numpy()).all()


@pytest.mark.parametrize("bad", [[1.0, 2.0], [2.0, np.nan], [2.0, np.inf], [], [[2.0, 5.0]]])
def test_return_period_table_rejects_bad_periods(bad: object) -> None:
    with pytest.raises(ValueError):
        return_period_table(FIT, bad)  # type: ignore[arg-type]


def test_observed_value_probabilities() -> None:
    probs = observed_value_probabilities(SAMPLE, FIT)
    assert list(probs.columns) == [
        "observed_value",
        "non_exceedance_probability",
        "exceedance_probability",
        "return_period_years",
    ]
    np.testing.assert_array_equal(probs["observed_value"].to_numpy(), SAMPLE)
    np.testing.assert_allclose(
        probs["non_exceedance_probability"] + probs["exceedance_probability"],
        1.0,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        probs["return_period_years"].to_numpy(),
        1.0 / probs["exceedance_probability"].to_numpy(),
        rtol=1e-12,
    )


def test_observed_value_probabilities_validate_input() -> None:
    with pytest.raises(ValueError):
        observed_value_probabilities([1.0, 2.0], FIT)


def test_unrepresentable_return_period_is_rejected() -> None:
    too_large = 1e20
    with pytest.raises(ValueError, match="too large to represent"):
        non_exceedance_probability(too_large)
    with pytest.raises(ValueError, match="too large to represent"):
        return_period_table(FIT, [10.0, too_large])
    with pytest.raises(ValueError, match="too large to represent"):
        validate_return_periods([too_large])


def test_extreme_return_period_reduced_variates_are_finite_and_stable() -> None:
    periods = np.array([1e12, 1e15])
    table = return_period_table(FIT, periods)
    y = -np.log(-np.log1p(-1.0 / periods))
    np.testing.assert_allclose(table["reduced_variate"].to_numpy(), y, rtol=1e-12)
    assert np.all(np.isfinite(table["reduced_variate"].to_numpy()))
    np.testing.assert_allclose(
        table["reduced_variate"].to_numpy(), reduced_variates(periods, FIT)
    )
    assert np.all(table["non_exceedance_probability"].to_numpy() < 1.0)


@pytest.mark.parametrize("bad_q", [[0.0], [1.0], [np.nan], [np.inf], [-0.1]])
@pytest.mark.parametrize("family", ["gumbel", "gev"])
def test_distribution_reduced_variates_validate_probabilities(
    bad_q: list[float], family: str
) -> None:
    fit = FIT if family == "gumbel" else GEVFit(
        loc=FIT.loc, scale=FIT.scale, shape=0.1, method="mom",
        sample_size=FIT.sample_size,
    )
    with pytest.raises(ValueError):
        distributions.reduced_variates(bad_q, fit)


def test_return_period_table_rejects_non_finite_reduced_variates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analysis, "reduced_variates", lambda periods, fit: np.array([np.nan])
    )
    with pytest.raises(RuntimeError, match="reduced variates are not finite"):
        return_period_table(FIT, [10.0])


def test_return_period_table_rejects_non_finite_quantiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analysis.distributions, "quantiles", lambda q, fit: np.array([np.inf])
    )
    with pytest.raises(RuntimeError, match="quantiles are not finite"):
        return_period_table(FIT, [10.0])
