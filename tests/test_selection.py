"""Tests for the guided model-selection report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hydro_freq.cli import completion_script, main
from hydro_freq.distributions import available_families
from hydro_freq.selection import COLUMNS, format_selection, model_selection_report

SAMPLE = np.array([12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0])


def _reference_ams() -> list[float]:
    return json.loads(
        Path(__file__).resolve().parents[1]
        .joinpath("examples/hyfran_reference.json")
        .read_text(encoding="utf-8")
    )["ams"]


def test_report_structure_and_deltas() -> None:
    result = model_selection_report(
        SAMPLE, estimator="mle", n_bootstrap=100, random_state=3,
        return_periods=[10, 100],
    )
    assert list(result.rows.columns) == list(COLUMNS)
    assert list(result.rows["family"]) == available_families()
    assert result.rows["delta_aic"].min() == pytest.approx(0.0)
    assert result.rows["delta_bic"].min() == pytest.approx(0.0)
    assert np.isfinite(result.rows["longest_quantile"]).all()
    assert result.settings["sample_size"] == 10
    assert result.settings["random_state"] == 3
    assert result.settings["longest_period"] == 100.0


def test_notes_include_caveats_and_tail_guidance() -> None:
    result = model_selection_report(
        _reference_ams(), estimator="mle", n_bootstrap=100, random_state=1,
        return_periods=[10, 100, 1000],
    )
    text = " ".join(result.notes)
    assert "does not choose a distribution" in text
    assert "delta AIC < 2" in text
    assert "Anderson-Darling weights the tails" in text
    assert "heavier tail" in text
    assert "more than 20%" in text
    assert format_selection(result).startswith("Guided model-selection evidence")


def test_non_mle_omits_information_criteria() -> None:
    result = model_selection_report(
        SAMPLE, estimator="mom", n_bootstrap=100, random_state=2
    )
    assert result.rows["aic"].isna().all()
    assert result.rows["delta_aic"].isna().all()
    assert any("not MLE" in note for note in result.notes)


def test_report_is_reproducible_and_json_safe() -> None:
    kwargs = {"n_bootstrap": 100, "random_state": 9, "return_periods": [10, 100]}
    first = model_selection_report(SAMPLE, **kwargs)
    second = model_selection_report(SAMPLE, **kwargs)
    np.testing.assert_array_equal(first.rows.to_numpy(), second.rows.to_numpy())
    json.dumps(first.to_dict(), allow_nan=False)


def test_cli_select_text_json_csv_and_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")

    assert main([
        "select", str(csv), "-c", "flow", "-n", "100", "-s", "4",
        "-T", "10", "100", "-j",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["rows"]) == len(available_families())
    assert payload["settings"]["random_state"] == 4

    assert main([
        "select", str(csv), "-c", "flow", "-n", "100", "-s", "4",
        "-f", "csv", "-o", str(tmp_path / "select.csv"),
    ]) == 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / "select.csv").read_text(encoding="utf-8").startswith("family,")

    with pytest.raises(SystemExit) as excinfo:
        main(["select", "-h"])
    assert excinfo.value.code == 0
    assert "--bootstrap" in capsys.readouterr().out
    assert "select" in completion_script("bash")
