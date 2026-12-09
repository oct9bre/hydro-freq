"""Tests for the cross-distribution comparison table (E5)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hydro_freq.cli import main
from hydro_freq.distributions import available_families
from hydro_freq.comparison import COLUMNS, compare_distributions
from hydro_freq.data import AMSData
from hydro_freq.estimation import fit_distribution
from hydro_freq.report import build_report, report_to_dict

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])


def test_comparison_covers_every_family() -> None:
    table = compare_distributions(SAMPLE)
    assert list(table.columns) == list(COLUMNS)
    assert list(table["family"]) == available_families()
    assert np.isfinite(table["ks_statistic"]).all()
    assert np.isfinite(table["ad_statistic"]).all()
    assert (table["ad_statistic"] > 0).all()


def test_information_criteria_only_for_mle() -> None:
    mle = compare_distributions(SAMPLE, estimator="mle")
    mom = compare_distributions(SAMPLE, estimator="mom")
    assert (mle["likelihood_label"] == "maximised").all()
    assert np.isfinite(mle["aic"]).all() and np.isfinite(mle["bic"]).all()
    assert (mom["likelihood_label"] == "at_estimate").all()
    assert mom["aic"].isna().all() and mom["bic"].isna().all()


def test_comparison_appears_in_report_and_json() -> None:
    data = AMSData(values=SAMPLE, name="X", imported_count=8, active_count=8)
    fit = fit_distribution(SAMPLE, "gumbel", "mle")
    report = build_report(
        data, fit, distribution_comparison=compare_distributions(SAMPLE)
    )
    payload = report_to_dict(report)
    assert len(payload["distribution_comparison"]) == len(available_families())
    json.dumps(payload, allow_nan=False)


def test_cli_compare_json(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "series.csv"
    path.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    code = main([
        str(path), "--value-column", "flow", "--compare", "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["distribution_comparison"]) == len(available_families())
