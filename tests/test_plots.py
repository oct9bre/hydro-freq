"""Tests for the plotting module and CLI plot output (E6)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.axes import Axes

from hydro_freq.analysis import return_period_table
from hydro_freq.cli import main
from hydro_freq.distributions import available_families
from hydro_freq.estimation import fit_distribution
from hydro_freq.plots import (
    plot_distribution_comparison,
    plot_frequency_curve,
    plot_qq,
    plot_return_period_curve,
    save_plot,
)
from hydro_freq.uncertainty import bootstrap_quantile_intervals

SAMPLE = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
FIT = fit_distribution(SAMPLE, "gumbel", "mom")


def test_frequency_curve_saves_and_uses_fit_data(tmp_path: Path) -> None:
    target = tmp_path / "frequency.png"
    ax = plot_frequency_curve(SAMPLE, FIT, plotting_position="cunnane")
    assert isinstance(ax, Axes)
    assert ax.get_xlabel() == "Non-exceedance probability q"
    assert len(ax.collections[0].get_offsets()) == SAMPLE.size
    assert len(ax.lines) == 1
    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        140.57839355969136 + 17.188733853924695 * (-np.log(-np.log(np.linspace(0.001, 0.999, 300)))),
        rtol=1e-12,
    )
    save_plot(ax, target)
    assert target.exists() and target.stat().st_size > 0


def test_return_period_curve_log_axis_and_band(tmp_path: Path) -> None:
    periods = [2.0, 10.0, 100.0]
    intervals = bootstrap_quantile_intervals(
        FIT, periods, confidence_level=0.9, n_bootstrap=100, random_state=1
    )
    ax = plot_return_period_curve(FIT, periods, intervals=intervals)
    assert ax.get_xscale() == "log"
    assert ax.get_xlabel() == "Return period T (years)"
    np.testing.assert_allclose(
        ax.lines[0].get_ydata(), return_period_table(FIT, periods)["quantile"].to_numpy()
    )
    assert len(ax.collections) >= 1
    save_plot(ax, tmp_path / "return.svg")


def test_distribution_comparison_overlay(tmp_path: Path) -> None:
    ax = plot_distribution_comparison(SAMPLE, estimator="mle", return_periods=[2, 10, 100])
    assert len(ax.lines) == len(available_families())
    labels = {line.get_label() for line in ax.lines}
    assert labels == {f"{family} (mle)" for family in available_families()}
    assert ax.get_xscale() == "log"
    save_plot(ax, tmp_path / "comparison.pdf")


def test_qq_plot_has_reference_line(tmp_path: Path) -> None:
    ax = plot_qq(SAMPLE, FIT)
    assert len(ax.lines) == 1
    assert ax.lines[0].get_linestyle() == "--"
    save_plot(ax, tmp_path / "qq.png")


def test_cli_plot_saves_file_without_polluting_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    image = tmp_path / "cli_plot.png"
    code = main([
        str(csv), "--value-column", "flow", "--plot", str(image), "--json",
    ])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert json.loads(captured.out)["fit"]["method"] == "mom"
    assert image.exists() and image.stat().st_size > 0


def test_cli_rejects_unsupported_plot_suffix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    code = main([
        str(csv), "--value-column", "flow", "--plot", str(tmp_path / "plot.txt"),
    ])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "Unsupported plot suffix" in captured.err


def test_save_plot_to_stdout_writes_png(capsysbinary: pytest.CaptureFixture[bytes]) -> None:
    ax = plot_qq(SAMPLE, FIT)
    save_plot(ax, "-")
    data = capsysbinary.readouterr().out
    assert data.startswith(b"\x89PNG\r\n\x1a\n")


def test_cli_plot_to_stdout_emits_only_image(tmp_path: Path) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-m", "hydro_freq.cli", "plot", str(csv), "-c", "flow", "-p", "-"],
        capture_output=True, env=env, check=False,
    )
    assert result.returncode == 0
    assert result.stdout.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"HYDRO-FREQ" not in result.stdout
    assert b"frequency" not in result.stdout


def test_cli_rejects_json_with_stdout_plot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["plot", str(csv), "-c", "flow", "-p", "-", "-j"])
    assert exc.value.code == 2
    assert "writes only the image" in capsys.readouterr().err


def test_cli_stdout_plot_exits_quietly_on_broken_pipe(tmp_path: Path) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("flow\n" + "\n".join(str(v) for v in SAMPLE) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.Popen(
        [sys.executable, "-m", "hydro_freq.cli", "plot", str(csv),
         "-c", "flow", "-p", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    assert process.stdout is not None
    process.stdout.close()  # consumer disappears before the PNG is written
    stderr = process.stderr.read().decode("utf-8") if process.stderr else ""
    code = process.wait(timeout=60)
    assert code == 0
    assert "BrokenPipe" not in stderr
    assert "Exception ignored" not in stderr


def test_distribution_comparison_skips_failed_families() -> None:
    from hydro_freq.comparison import compare_distributions

    values = np.array([10.0, 20.0, 30.0])
    table = compare_distributions(values, estimator="mle")
    expected = table[
        table["loc"].notna() & table["scale"].notna() & table["shape"].notna()
    ]
    ax = plot_distribution_comparison(values, estimator="mle", return_periods=[2, 10])
    labels = {line.get_label() for line in ax.lines}
    assert labels == {f"{family} (mle)" for family in expected["family"]}
    for line in ax.lines:
        assert np.all(np.isfinite(line.get_ydata()))
