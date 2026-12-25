"""Tests for the Unix-style CLI conventions and subcommands."""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import pytest

from hydro_freq.cli import build_parser, completion_script, main
from hydro_freq.distributions import available_families

SAMPLE = [12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0]


def _csv(tmp_path: Path) -> str:
    path = tmp_path / "series.csv"
    path.write_text(
        "year,flow\n" + "\n".join(f"{y},{v}" for y, v in zip(range(2015, 2025), SAMPLE)) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _json(args: list[str], capsys: pytest.CaptureFixture[str]) -> dict:
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def test_old_form_and_analyze_subcommand_are_identical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = _csv(tmp_path)
    old = _json([csv, "-c", "flow", "-d", "gev", "-e", "mle", "-T", "10", "-j"], capsys)
    new = _json(["analyze", csv, "-c", "flow", "-d", "gev", "-e", "mle", "-T", "10", "-j"], capsys)
    assert old == new


def test_short_and_long_flags_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = _csv(tmp_path)
    short = _json([csv, "-c", "flow", "-e", "mle", "-T", "10", "-j"], capsys)
    long = _json([csv, "--value-column", "flow", "--estimator", "mle",
                  "--return-periods", "10", "--json"], capsys)
    assert short == long


def test_compare_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _json(["compare", _csv(tmp_path), "-c", "flow", "-e", "mle", "-j"], capsys)
    assert len(payload["distribution_comparison"]) == len(available_families())


def test_hyfran_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    text = _json(["hyfran", "-j"], capsys)
    assert text["all_within_rounding"] is True


def test_project_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = _csv(tmp_path)
    saved = tmp_path / "p.json"
    assert main([
        "analyze", csv, "-c", "flow", "--year-column", "year",
        "-e", "mle", "-S", str(saved), "-q",
    ]) == 0
    capsys.readouterr()
    shown = _json(["project", "show", str(saved), "-j"], capsys)
    assert shown["config"]["estimator"] == "mle"
    rerun = _json(["project", "run", str(saved), "-j"], capsys)
    assert rerun["project"]["fingerprint"] == shown["fingerprint"]


def test_plot_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "out.svg"
    code = main([
        "plot", _csv(tmp_path), "-c", "flow", "-p", str(target),
        "--plot-kind", "qq", "-j",
    ])
    assert code == 0
    capsys.readouterr()
    assert target.exists() and target.stat().st_size > 0


def test_stdin_input(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("flow\n12\n15\n18\n22\n"))
    payload = _json(["analyze", "-", "-c", "flow", "-j"], capsys)
    assert payload["dataset"]["name"] == "stdin"
    assert payload["dataset"]["active_count"] == 4


def test_format_csv_is_pure_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "analyze", _csv(tmp_path), "-c", "flow", "-f", "csv",
        "-T", "10", "-o", str(tmp_path / "table.csv"),
    ]) == 0
    assert capsys.readouterr().out == ""
    lines = (tmp_path / "table.csv").read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "return_period_years,non_exceedance_probability,reduced_variate,quantile"
    assert len(lines) == 2


def test_color_rules(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                     monkeypatch: pytest.MonkeyPatch) -> None:
    csv = _csv(tmp_path)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert main([csv, "-c", "flow", "--color", "never"]) == 0
    assert "\033[" not in capsys.readouterr().out
    assert main([csv, "-c", "flow", "--color", "always"]) == 0
    assert "\033[" in capsys.readouterr().out
    monkeypatch.setenv("NO_COLOR", "1")
    assert main([csv, "-c", "flow", "--color", "always"]) == 0
    assert "\033[" not in capsys.readouterr().out
    monkeypatch.delenv("NO_COLOR", raising=False)
    plain = main([csv, "-c", "flow", "--color", "never"])
    plain_out = capsys.readouterr().out
    assert plain == 0
    coloured = main([csv, "-c", "flow", "--color", "always"])
    coloured_out = capsys.readouterr().out
    assert coloured == 0
    assert re.sub(r"\033\[[0-9;]*m", "", coloured_out) == plain_out

    payload = _json([csv, "-c", "flow", "--color", "always", "-j"], capsys)
    assert payload["fit"]["method"] == "mom"

    assert main([csv, "-c", "flow", "-f", "csv", "--color", "always"]) == 0
    csv_out = capsys.readouterr().out
    assert "\033[" not in csv_out
    assert csv_out.startswith("return_period_years")

    output = tmp_path / "report.txt"
    assert main([csv, "-c", "flow", "--color", "always", "-o", str(output)]) == 0
    assert capsys.readouterr().out == ""
    assert "\033[" not in output.read_text(encoding="utf-8")

    assert main([csv, "-c", "flow", "--ascii", "--color", "never"]) == 0
    ascii_out = capsys.readouterr().out
    assert all(ord(char) < 128 for char in ascii_out)

    assert main([csv, "-c", "flow", "--no-bars", "--color", "never"]) == 0
    assert "Size" not in capsys.readouterr().out

    assert main([csv, "-c", "flow", "--color", "never", "--verbose"]) == 0
    verbose = capsys.readouterr().out
    assert "reduced_variate" in verbose
    assert "\033[" not in verbose


def test_explain_adds_notes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([
        "analyze", _csv(tmp_path), "-c", "flow", "--explain",
    ]) == 0
    out = capsys.readouterr().out
    assert "q = 1 - 1/T" in out
    assert "HYFRAN u" in out

    assert main([
        "analyze", _csv(tmp_path), "-c", "flow", "--explain", "--color", "always",
    ]) == 0
    styled = re.sub(r"\033\[[0-9;]*m", "", capsys.readouterr().out)
    assert "q = 1 - 1/T" in styled
    assert "HYFRAN u" in styled


def test_version_and_completion(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "hydro-freq" in capsys.readouterr().out
    for shell in ("bash", "zsh", "fish"):
        assert main(["--print-completion", shell]) == 0
        assert "hydro-freq" in capsys.readouterr().out
    assert all(sub in completion_script("bash") for sub in ("analyze", "compare", "hyfran"))
    assert build_parser().prog == "hydro-freq"


def _help_text(args: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as excinfo:
        main([*args, "-h"])
    assert excinfo.value.code == 0
    return capsys.readouterr().out


def test_help_describes_sparse_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert "Reference JSON file" in _help_text(["hyfran"], capsys)
    assert "Project JSON file" in _help_text(["project", "run"], capsys)
    assert "Project JSON file" in _help_text(["project", "show"], capsys)
    assert main(["-h"]) == 0
    top = capsys.readouterr().out
    assert "Print a shell completion script" in top
    assert "Install shell completion and exit" in top
    assert "Colour text output" in top


def test_install_completion_rejects_unknown_shell(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--install-completion", "bogus"])
    assert excinfo.value.code == 2
    assert "invalid --install-completion" in capsys.readouterr().err


def test_help_hides_irrelevant_flags(capsys: pytest.CaptureFixture[str]) -> None:
    compare_help = _help_text(["compare"], capsys)
    assert "  --compare " not in compare_help
    assert "  --diagnostics " not in compare_help
    plot_help = _help_text(["plot"], capsys)
    assert "  --compare " not in plot_help
    assert "  --diagnostics " not in plot_help


def test_usage_vs_runtime_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = _csv(tmp_path)
    assert main([csv, "-c", "missing"]) == 1
    capsys.readouterr()
    with pytest.raises(SystemExit) as excinfo:
        main([csv, "-d", "chi"])
    assert excinfo.value.code == 2
    capsys.readouterr()


def test_quiet_still_writes_output_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "quiet.txt"
    assert main([_csv(tmp_path), "-c", "flow", "-q", "-o", str(output)]) == 0
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == ""
    assert "HYDRO-FREQ" in output.read_text(encoding="utf-8")
