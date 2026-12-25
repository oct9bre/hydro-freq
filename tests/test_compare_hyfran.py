"""Tests for the HYFRAN/reference comparison stage (GS5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.pop("ams"), "missing required key"),
        (lambda r: r.__setitem__("return_periods_years", [1, 2, 3, 4, 5, 6, 7]), "greater than 1"),
        (lambda r: r.__setitem__("hyfran_quantiles_mm", [1, 2]), "align"),
        (lambda r: r.__setitem__("return_periods_years", [5, 10, 20, 50, 100, 200, "x"]), "numeric sequences"),
    ],
)
def test_reference_structure_validation(mutate, message: str) -> None:
    reference = _reference()
    mutate(reference)
    with pytest.raises(ValueError, match=message):
        compare_hyfran_reference(reference)


def test_reference_must_be_an_object_and_json_errors_are_clear(tmp_path, capsys) -> None:
    with pytest.raises(ValueError, match="JSON object"):
        compare_hyfran_reference([])  # type: ignore[arg-type]
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        compare.main(["--reference", str(bad), "--json"])
    assert excinfo.value.code == 2
    assert "Malformed HYFRAN reference JSON" in capsys.readouterr().err
    non_object = tmp_path / "list.json"
    non_object.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        compare.main(["--reference", str(non_object), "--json"])
    assert excinfo.value.code == 2
    assert "must be a JSON object" in capsys.readouterr().err
