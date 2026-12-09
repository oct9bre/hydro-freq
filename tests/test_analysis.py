"""Tests for return-period tables and observed-value probabilities (stage 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hydro_freq.analysis import (
    DEFAULT_RETURN_PERIODS,
    RETURN_PERIOD_COLUMNS,
    non_exceedance_probability,
    observed_value_probabilities,
    return_period_table,
)
from hydro_freq.distributions.gumbel import ppf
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
