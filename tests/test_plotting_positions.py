"""Tests for empirical plotting positions (stage 5)."""

from __future__ import annotations

import numpy as np
import pytest

from hydro_freq.plotting_positions import (
    PLOTTING_POSITION_FORMULAS,
    plotting_positions,
)

SAMPLE = [30.0, 10.0, 20.0]
N = 3


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("weibull", [1 / 4, 2 / 4, 3 / 4]),
        ("hazen", [0.5 / 3, 1.5 / 3, 2.5 / 3]),
        ("cunnane", [0.6 / 3.2, 1.6 / 3.2, 2.6 / 3.2]),
        ("gringorten", [0.56 / 3.12, 1.56 / 3.12, 2.56 / 3.12]),
    ],
)
def test_plotting_position_formulas(method: str, expected: list[float]) -> None:
    table = plotting_positions(SAMPLE, method)
    assert list(table.columns) == [
        "rank",
        "observed_value",
        "non_exceedance_probability",
        "empirical_return_period",
    ]
    np.testing.assert_array_equal(table["rank"].to_numpy(), [1, 2, 3])
    np.testing.assert_array_equal(table["observed_value"].to_numpy(), [10.0, 20.0, 30.0])
    np.testing.assert_allclose(
        table["non_exceedance_probability"].to_numpy(), expected, rtol=1e-14
    )
    np.testing.assert_allclose(
        table["empirical_return_period"].to_numpy(),
        1.0 / (1.0 - np.asarray(expected)),
        rtol=1e-14,
    )


def test_plotting_positions_are_bounded_and_ordered() -> None:
    sample = np.array([5.0, 1.0, 9.0, 3.0, 7.0, 11.0])
    for method in PLOTTING_POSITION_FORMULAS:
        q = plotting_positions(sample, method)["non_exceedance_probability"].to_numpy()
        assert np.all(q > 0) and np.all(q < 1)
        assert np.all(np.diff(q) > 0)


def test_default_is_weibull() -> None:
    default = plotting_positions(SAMPLE)
    weibull = plotting_positions(SAMPLE, "weibull")
    np.testing.assert_array_equal(
        default["non_exceedance_probability"].to_numpy(),
        weibull["non_exceedance_probability"].to_numpy(),
    )


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown plotting position"):
        plotting_positions(SAMPLE, "hyfran")


def test_invalid_values_rejected() -> None:
    with pytest.raises(ValueError):
        plotting_positions([1.0, np.nan, 3.0])


@pytest.mark.parametrize("method", list(PLOTTING_POSITION_FORMULAS))
def test_tied_observations_share_average_rank_and_plotting_position(
    method: str,
) -> None:
    table = plotting_positions([20.0, 10.0, 10.0], method)
    np.testing.assert_array_equal(table["observed_value"].to_numpy(), [10.0, 10.0, 20.0])
    np.testing.assert_allclose(table["rank"].to_numpy(), [1.5, 1.5, 3.0])
    q = table["non_exceedance_probability"].to_numpy()
    assert q[0] == q[1]
    assert q[2] > q[0]
    assert table["empirical_return_period"].to_numpy()[0] == pytest.approx(
        table["empirical_return_period"].to_numpy()[1]
    )
