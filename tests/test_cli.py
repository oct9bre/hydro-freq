"""Tests for the minimal CLI (stage 8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hydro_freq.cli import main

CSV_TEXT = "site,flow\nA,120\nA,145\nA,132\nA,167\nA,151\nA,138\nA,190\nA,161\n"


def _csv(tmp_path: Path) -> str:
    path = tmp_path / "series.csv"
    path.write_text(CSV_TEXT, encoding="utf-8")
    return str(path)


def test_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main([_csv(tmp_path), "--value-column", "flow", "--units", "m3/s"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Estimator: mom" in captured.out
    assert "Units: m3/s" in captured.out
    assert "Return periods:" in captured.out
    assert captured.err == ""


def test_json_output_is_pure_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        _csv(tmp_path), "--value-column", "flow",
        "--estimator", "mom", "--return-periods", "2", "10", "100", "--json",
    ])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["fit"]["method"] == "mom"
    assert len(payload["return_periods"]) == 3
    assert payload["information_criteria"]["aic"] is None


def test_mle_json_has_information_criteria(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main([_csv(tmp_path), "--value-column", "flow", "--estimator", "mle", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fit"]["converged"] is True
    assert payload["information_criteria"]["aic"] > 0


def test_optional_sections(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        _csv(tmp_path), "--value-column", "flow",
        "--plotting-position", "gringorten",
        "--diagnostics", "--intervals",
        "--bootstrap", "100", "--seed", "7",
        "--confidence-level", "0.9", "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["plotting_positions"]) == 8
    assert set(payload["diagnostics"]) == {"ks", "anderson_darling"}
    assert payload["diagnostics"]["ks"]["n_bootstrap"] == 100
    assert payload["diagnostics"]["ks"]["random_state"] == 7
    assert payload["quantile_intervals"]["confidence_level"] == 0.9
    assert payload["quantile_intervals"]["n_successful"] == 100
    assert any("HYFRAN" in warning for warning in payload["warnings"])


def test_normal_distribution_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        _csv(tmp_path), "--value-column", "flow",
        "--distribution", "normal", "--estimator", "mle", "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fit"]["distribution"] == "normal"
    assert payload["information_criteria"]["k"] == 2


def test_invalid_estimator_exits_via_argparse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([_csv(tmp_path), "--value-column", "flow", "--estimator", "gev"])
    assert excinfo.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--value-column", "missing"],
        ["--return-periods", "1", "2"],
        ["--diagnostics", "--bootstrap", "5"],
    ],
)
def test_errors_go_to_stderr_without_stdout_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    code = main([_csv(tmp_path), "--value-column", "flow", *args])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "error:" in captured.err
