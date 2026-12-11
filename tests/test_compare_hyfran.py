"""Tests for the HYFRAN/reference comparison stage (GS5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hydro_freq import compare
from hydro_freq.compare import compare_hyfran_reference, format_comparison

REFERENCE_PATH = compare.DEFAULT_REFERENCE


def _reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def test_reference_fixture_records_all_69_rows() -> None:
    reference = _reference()
    assert len(reference["ams"]) == 69
    assert reference["imported_count"] == reference["active_count"] == 69
    assert len(reference["return_periods_years"]) == 7
    assert reference["hyfran_estimator"] == "unknown"


def test_default_reference_is_bundled_with_the_package() -> None:
    root = Path(__file__).resolve().parents[1]
    repo_copy = (root / "examples" / "hyfran_reference.json").read_text(encoding="utf-8")
    assert "data" in str(compare.DEFAULT_REFERENCE)
    assert compare.DEFAULT_REFERENCE.read_text(encoding="utf-8") == repo_copy


def test_gev_mle_matches_all_seven_hyfran_quantiles() -> None:
    result = compare_hyfran_reference(_reference(), estimator="mle")
    assert result["distribution"] == "gev"
    assert result["n_observed"] == 69
    assert result["all_within_rounding"] is True
    assert result["max_abs_difference"] <= 0.5
    assert result["maximised_log_likelihood"] is not None
    assert result["uncertainty_compared"] is False
    np.testing.assert_array_equal(
        result["return_periods_years"], [5, 10, 20, 50, 100, 200, 1000]
    )


def test_other_estimators_do_not_match_reference() -> None:
    reference = _reference()
    for estimator in ("mom", "pwm"):
        result = compare_hyfran_reference(reference, estimator=estimator)
        assert result["all_within_rounding"] is False
        assert result["max_abs_difference"] > 1.0


def test_comparison_notes_and_ordering() -> None:
    result = compare_hyfran_reference(_reference())
    assert any("estimator was not recorded" in note for note in result["notes"])
    assert any("all 69 rows are genuine" in note for note in result["notes"])
    assert any("uncertainty was not compared" in note for note in result["notes"])
    text = format_comparison(result)
    assert "1. Sample" in text
    assert "2. Moments" in text
    assert "3. Parameters" in text
    assert "4. Quantiles" in text
    assert "5. Uncertainty" in text
    assert "all within reported rounding: True" in text


def test_compare_cli_json(tmp_path, capsys) -> None:
    code = compare.main(["--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_within_rounding"] is True
    assert payload["estimator"] == "mle"
