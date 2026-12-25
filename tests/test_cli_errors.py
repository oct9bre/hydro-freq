"""Tests for concise, predictable CLI error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from hydro_freq import cli


def _csv(tmp_path: Path) -> str:
    path = tmp_path / "series.csv"
    path.write_text(
        "flow\n" + "\n".join(str(value) for value in range(12, 22)) + "\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["analyze", "CSV", "-c", "flow", "-e", "mle", "-T", "10", "-"],
         "invalid return period '-'"),
        (["analyze", "CSV", "-c", "flow", "-r", "mle"],
         "did you mean '-e'?"),
        (["analyz", "CSV"], "unknown command 'analyz'"),
        (["analyze", "CSV", "-c", "flow", "-e", "mle2"],
         "invalid estimator 'mle2'"),
        (["analyze", "CSV", "-c", "flow", "-d", "chi"],
         "invalid distribution 'chi'"),
        (["analyze", "CSV", "-c", "flow", "-e"],
         "-e needs a value"),
        (["--color"], "--color requires a value"),
        (["--color", "bogus"], "invalid --color 'bogus'"),
        (["notebooks/analyze", "CSV", "--units", "mm"], "unexpected argument"),
        (["analyze", "CSV", "extra.csv", "-c", "flow"], "unexpected argument"),
    ],
)
def test_typos_are_short_errors_with_usage_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected: str,
) -> None:
    args = [str(tmp_path / "series.csv") if token == "CSV" else token for token in argv]
    if not (tmp_path / "series.csv").exists():
        _csv(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(args)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected in captured.err
    assert "usage:" not in captured.err
    assert "--help" in captured.err
    assert "list.index" not in captured.err
    assert len(captured.err.strip().splitlines()) <= 2


def test_select_rejects_distribution_flag_without_self_suggestion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = _csv(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["select", csv, "-d", "gev"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "not valid for select" in err
    assert "did you mean '-d'" not in err
    assert len(err.strip().splitlines()) <= 2


def test_help_still_shows_full_usage(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["analyze", "-h"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage: hydro-freq analyze" in out
    assert "--estimator" in out
    assert "--return-periods" in out


def test_unexpected_failure_is_concise_unless_debugging(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv = _csv(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise KeyError("boom")

    monkeypatch.setattr(cli, "run_project", boom)
    assert cli.main([csv, "-c", "flow"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unexpected failure" in captured.err
    assert "HYDRO_FREQ_DEBUG=1" in captured.err
    assert "Traceback" not in captured.err

    monkeypatch.setenv("HYDRO_FREQ_DEBUG", "1")
    with pytest.raises(KeyError):
        cli.main([csv, "-c", "flow"])


def test_project_without_action_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["project"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ACTION" in captured.err
    assert "--help" in captured.err
    assert "unexpected failure" not in captured.err


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("{not json", "Malformed HYFRAN reference JSON"),
        ('"text"', "HYFRAN reference must be a JSON object"),
        ("[]", "HYFRAN reference must be a JSON object"),
        ("{}", "missing required key"),
        ('{"ams": [1, 2], "return_periods_years": [10], "hyfran_quantiles_mm": [2]}',
         "at least 3"),
    ],
)
def test_hyfran_reference_errors_are_concise_data_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payload: str,
    expected: str,
) -> None:
    path = tmp_path / "reference.json"
    path.write_text(payload, encoding="utf-8")
    assert cli.main(["hyfran", "--reference", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert expected in captured.err
    assert "Traceback" not in captured.err
    assert "unexpected failure" not in captured.err


def test_project_show_and_run_report_malformed_nested_project_as_data_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        '{"schema_version": 1, "engine_version": "x", '
        '"dataset": [], "config": {}, "notes": []}',
        encoding="utf-8",
    )
    assert cli.main(["project", "show", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "dataset must be a JSON object" in captured.err
