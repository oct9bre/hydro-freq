"""Regression tests for Pearson III / log-Pearson III interior MLE.

The old L-BFGS-B search started at the method-of-moments fit and could report
convergence without moving, returning MoM parameters as a "maximum".  These
cases pin the interior optimum found by an independent Nelder-Mead search and
the honest failure mode when no interior maximum exists.

Independent check: SciPy Nelder-Mead over (loc, log(scale), skew) with
``|skew| < 2`` and several starting skews, applied to the same validated
sample.  The expected log-likelihoods are the best values that search reached.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import skew as sample_skew

from hydro_freq.comparison import COLUMNS, compare_distributions
from hydro_freq.selection import COLUMNS as SELECTION_COLUMNS, model_selection_report
from hydro_freq.estimation import logpearson3 as L, pearson3 as P

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def flows(name: str) -> list[float]:
    with (EXAMPLES / name).open(encoding="utf-8", newline="") as stream:
        return [float(row["flow"]) for row in csv.DictReader(stream)]


HYFRAN = json.loads((EXAMPLES / "hyfran_reference.json").read_text())["ams"]

# (estimator module, sample, independent best log-likelihood)
CASES = [
    (L, flows("ams_penobscot_30yr.csv"), -167.384),
    (P, flows("ams_penobscot_mock_30yr.csv"), -178.005),
    (P, HYFRAN, -301.667),
    (L, HYFRAN, -303.032),
]


@pytest.mark.parametrize("mod,x,best", CASES)
def test_mle_reaches_the_interior_maximum(
    mod: Any, x: list[float], best: float
) -> None:
    fit = mod.maximum_likelihood(x)
    assert np.isfinite(fit.log_likelihood)
    assert abs(fit.shape) < 2
    assert fit.log_likelihood >= best - 0.01


def test_mle_is_not_the_mom_start() -> None:
    x = np.asarray(flows("ams_penobscot_mock_30yr.csv"))
    mle = P.maximum_likelihood(x)
    # The raw MoM fit has support edge inside this sample, so the public MoM
    # estimator rejects it; MLE still nudges that start inside the support.
    with pytest.raises(ValueError, match="support"):
        P.method_of_moments(x)
    raw_mom = [float(np.mean(x)), float(np.std(x, ddof=0)), float(sample_skew(x, bias=True))]
    assert not np.allclose([mle.loc, mle.scale, mle.shape], raw_mom)


def test_no_interior_maximum_must_raise() -> None:
    with pytest.raises(RuntimeError, match="no interior maximum|skew"):
        P.maximum_likelihood(flows("ams_penobscot_30yr.csv"))


def test_comparison_keeps_every_family_when_one_fails() -> None:
    table = compare_distributions(flows("ams_penobscot_30yr.csv"), estimator="mle")
    assert list(table.columns) == list(COLUMNS)
    assert len(table) == 8  # one row per family, including the failed one
    failed = table.loc[table["likelihood_label"] == "failed"]
    assert list(failed["family"]) == ["pearson3"]
    assert np.isnan(failed["log_likelihood"].iloc[0])
    assert "pearson3" in table.attrs["failures"]
    logpearson = table.loc[table["family"] == "logpearson3", "aic"].iloc[0]
    assert logpearson == pytest.approx(340.77, abs=0.02)


def test_selection_keeps_failed_family_with_missing_quantile() -> None:
    result = model_selection_report(
        flows("ams_penobscot_30yr.csv"), estimator="mle", return_periods=[100]
    )
    assert list(result.rows.columns) == list(SELECTION_COLUMNS)
    failed = result.rows.loc[
        result.rows["longest_quantile"].isna(), "family"
    ].tolist()
    assert failed == ["pearson3"]
    assert any("pearson3" in note for note in result.notes)
