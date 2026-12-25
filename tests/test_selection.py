"""Tests for the guided model-selection report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hydro_freq import selection as selection_module
from hydro_freq.cli import completion_script, main
from hydro_freq.diagnostics import GOFResult
from hydro_freq.distributions import available_families
from hydro_freq.selection import (
    COLUMNS,
    format_selection,
    format_selection_polished,
    model_selection_report,
)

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
    # Pearson III MLE has no interior maximum on this short sample.  It must
    # stay visible with an honest missing quantile, never an invented number.
    failed = result.rows.loc[result.rows["longest_quantile"].isna(), "family"].tolist()
    assert failed == ["pearson3"]
    assert any("pearson3" in note for note in result.notes)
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


def test_polished_selection_keeps_caveats_and_full_fingerprint() -> None:
    result = model_selection_report(
        SAMPLE, estimator="mle", n_bootstrap=100, random_state=3,
        return_periods=[10, 50], name="my_data", units="mm",
    )
    assert result.settings["name"] == "my_data"
    assert result.settings["units"] == "mm"
    text = format_selection_polished(result, "abc123full")
    assert text.startswith("  HYDRO-FREQ — Model Selection")
    assert "Dataset          my_data" in text
    assert "Units            mm" in text
    assert "Periods          10, 50 years" in text
    assert "quantiles at the longest period (50 years)" in text
    assert "EVIDENCE (ranked by delta AIC" in text
    assert "fingerprint  abc123full" in text
    assert "does not choose a distribution" in text
    assert "hydro-freq explain select" in text
    assert "hydro-freq explain p-value" in text
    assert "chi2_low_expected_count" not in text
    json.dumps(result.to_dict(), allow_nan=False)


def test_fast_default_reports_raw_statistics_without_p_values() -> None:
    result = model_selection_report(
        SAMPLE, estimator="mle", return_periods=[10, 50], name="series", units="mm"
    )
    assert result.settings["n_bootstrap"] is None
    assert result.settings["p_values_calibrated"] is False
    assert result.settings["workers"] == 1
    fitted = result.rows[result.rows["family"] != "pearson3"]
    assert fitted["ks_statistic"].notna().all()
    assert fitted["chi2_statistic"].notna().all()
    assert fitted["ks_p_value"].isna().all()
    assert (fitted["n_successful"] == 0).all()
    assert (fitted["n_failed"] == 0).all()
    assert (fitted["n_skipped"] == 0).all()
    assert result.rows.loc[result.rows["family"] == "pearson3", "ks_statistic"].isna().all()
    text = format_selection_polished(result, "fp")
    assert "Bootstrap        off (p-values not calibrated)" in text
    assert "GOF p-values are NOT calibrated" in text
    assert "KS p" in text and "chi2 p" in text
    assert format_selection(result).startswith("Guided model-selection evidence")
    json.dumps(result.to_dict(), allow_nan=False)


def test_workers_do_not_change_numbers() -> None:
    kwargs = {"estimator": "mle", "n_bootstrap": 100, "random_state": 3,
              "return_periods": [10, 100]}
    serial = model_selection_report(SAMPLE, **kwargs)
    parallel = model_selection_report(SAMPLE, workers=2, **kwargs)
    pd.testing.assert_frame_equal(serial.rows, parallel.rows)
    assert parallel.settings["workers"] == 2

    with pytest.raises(ValueError, match="at least 1"):
        model_selection_report(SAMPLE, workers=0)


def test_polished_selection_handles_missing_information_criteria() -> None:
    result = model_selection_report(
        SAMPLE, estimator="mom", n_bootstrap=100, random_state=2
    )
    text = format_selection_polished(result, "fp")
    assert "—" in text
    assert "not MLE" in text
    assert "fingerprint  fp" in text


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
    pd.testing.assert_frame_equal(first.rows, second.rows)
    json.dumps(first.to_dict(), allow_nan=False)


def test_cli_select_text_json_csv_and_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")

    assert main([
        "select", str(csv), "-c", "flow", "--units", "mm", "-n", "100",
        "-s", "4", "-T", "10", "100", "-j",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["rows"]) == len(available_families())
    assert payload["settings"]["random_state"] == 4
    assert payload["settings"]["units"] == "mm"
    assert payload["settings"]["name"] == "series"

    assert main([
        "select", str(csv), "-c", "flow", "-n", "100", "-s", "4",
        "-f", "csv", "-o", str(tmp_path / "select.csv"),
    ]) == 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / "select.csv").read_text(encoding="utf-8").startswith("family,")

    assert main([
        "select", str(csv), "-c", "flow", "--units", "mm", "-T", "10", "100",
    ]) == 0
    out = capsys.readouterr().out
    assert "Bootstrap        off (p-values not calibrated)" in out
    assert "GOF p-values are NOT calibrated" in out
    assert "—" in out

    assert main([
        "select", str(csv), "-c", "flow", "--units", "mm", "-n", "100",
        "-s", "4", "-T", "10", "100",
    ]) == 0
    out = capsys.readouterr().out
    assert "HYDRO-FREQ — Model Selection" in out
    assert "Units            mm" in out
    assert "fingerprint  " in out
    assert "chi2_low_expected_count" not in out

    assert main([
        "select", str(csv), "-c", "flow", "-n", "100", "-s", "4",
        "-T", "10", "100", "-V",
    ]) == 0
    out = capsys.readouterr().out
    assert "Guided model-selection evidence" in out
    assert "chi2_low_expected_count" in out

    with pytest.raises(SystemExit) as excinfo:
        main(["select", "-h"])
    assert excinfo.value.code == 0
    assert "--bootstrap" in capsys.readouterr().out
    assert "select" in completion_script("bash")


def test_small_sample_keeps_ks_and_ad_when_chi_square_is_unavailable() -> None:
    result = model_selection_report(
        np.array([10.0, 20.0, 30.0]), estimator="mom", return_periods=[100]
    )
    assert len(result.rows) == len(available_families())
    fitted = result.rows[result.rows["shape"].notna()]
    assert fitted["ks_statistic"].notna().any()
    assert fitted["ad_statistic"].notna().any()
    assert fitted["chi2_statistic"].isna().all()
    assert any("chi-square" in note or "unavailable" in note for note in result.notes)


def test_constant_sample_produces_honest_missing_rows() -> None:
    result = model_selection_report([5.0] * 10)
    assert len(result.rows) == len(available_families())
    assert result.rows["longest_quantile"].isna().all()
    assert any("unavailable" in note for note in result.notes)
    text = format_selection(result)
    assert "Guided model-selection evidence" in text


def test_selection_rejects_unknown_estimator() -> None:
    with pytest.raises(ValueError, match="Unknown estimator"):
        model_selection_report(SAMPLE, estimator="chi")


def _gof_result(statistic: str, **overrides: object) -> GOFResult:
    values: dict[str, object] = {
        "statistic": statistic,
        "statistic_value": 0.1,
        "p_value": 0.4,
        "estimator": "mom",
        "n_bootstrap": 100,
        "n_successful": 95,
        "n_failed": 2,
        "n_skipped": 3,
        "random_state": 3,
    }
    values.update(overrides)
    return GOFResult(**values)  # type: ignore[arg-type]


def test_bootstrap_gof_omits_chi_square_without_losing_ks_ad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_gof(*_args: object, **_kwargs: object) -> dict[str, GOFResult]:
        return {
            "ks": _gof_result("ks"),
            "anderson_darling": _gof_result("anderson_darling"),
        }

    monkeypatch.setattr(selection_module, "goodness_of_fit", fake_gof)
    result = model_selection_report(
        SAMPLE, estimator="mom", n_bootstrap=100, random_state=3,
        return_periods=[10, 100],
    )
    assert list(result.rows.columns) == list(COLUMNS)
    fitted = result.rows[result.rows["shape"].notna()]
    assert fitted["ks_p_value"].notna().all()
    assert fitted["ad_p_value"].notna().all()
    assert fitted["chi2_statistic"].isna().all()
    assert fitted["chi2_p_value"].isna().all()
    assert (fitted["n_successful"] == 95).all()
    assert (fitted["n_failed"] == 2).all()
    assert (fitted["n_skipped"] == 3).all()
    assert any("chi-square" in note and "unavailable" in note for note in result.notes)


def test_bootstrap_failure_keeps_raw_statistics_and_counts_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_gof(*_args: object, **_kwargs: object) -> dict[str, GOFResult]:
        raise RuntimeError("bootstrap failed")

    monkeypatch.setattr(selection_module, "goodness_of_fit", fail_gof)
    result = model_selection_report(
        SAMPLE, estimator="mom", n_bootstrap=100, random_state=3,
        return_periods=[10, 100],
    )
    fitted = result.rows[result.rows["shape"].notna()]
    assert fitted["ks_statistic"].notna().all()
    assert fitted["ks_p_value"].isna().all()
    assert (fitted["n_successful"] == 0).all()
    assert (fitted["n_failed"] == 0).all()
    assert (fitted["n_skipped"] == 100).all()
    assert any("bootstrap goodness-of-fit unavailable" in note for note in result.notes)
