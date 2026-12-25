"""Tests for reproducible projects (P1-P4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hydro_freq.analysis import return_period_table
from hydro_freq.cli import main
from hydro_freq.data import AMSData
from hydro_freq.estimation import fit_distribution
from hydro_freq.project import (
    ENGINE_VERSION,
    SCHEMA_VERSION,
    AnalysisConfig,
    HydrologicalDataset,
    Project,
    load_dataset_csv,
    load_project,
    run_project,
    save_project,
)

VALUES = np.array([12.0, 15.0, 18.0, 22.0, 27.0, 31.0, 38.0, 45.0, 52.0, 60.0])
YEARS = np.arange(2015, 2025)


def _dataset() -> HydrologicalDataset:
    return HydrologicalDataset(
        years=YEARS, values=VALUES, name="Test", units="mm",
        imported_count=10, active_count=10,
    )


def _config(**changes: object) -> AnalysisConfig:
    settings: dict[str, object] = {
        "family": "gumbel",
        "estimator": "mom",
        "return_periods": (2.0, 10.0, 100.0),
        "n_bootstrap": 100,
        "random_state": 7,
    }
    settings.update(changes)
    return AnalysisConfig(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("years", "error"),
    [
        ([1, 2, 3], ValueError),
        ([1, 1, 2, 3, 4, 5, 6, 7, 8, 9], ValueError),
        (np.arange(2025, 2015, -1), ValueError),
        (np.arange(10, dtype=float), TypeError),
    ],
)
def test_dataset_rejects_bad_years(years: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        HydrologicalDataset(years=years, values=VALUES, active_count=10, imported_count=10)


def test_dataset_from_ams_data_and_roundtrip() -> None:
    ams = AMSData(values=VALUES, name="A", units="mm", imported_count=10, active_count=10)
    dataset = HydrologicalDataset.from_ams_data(ams)
    assert dataset.years_provided is False
    np.testing.assert_array_equal(dataset.years, np.arange(1, 11))
    assert dataset.to_ams_data().name == "A"
    assert dataset.excluded_count == 0
    restored = HydrologicalDataset.from_dict(dataset.to_dict())
    np.testing.assert_array_equal(restored.years, dataset.years)
    np.testing.assert_array_equal(restored.values, dataset.values)
    assert restored.name == dataset.name


def test_load_dataset_csv_with_inclusion(tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    path.write_text(
        "year,flow,active\n"
        "2015,12,True\n2016,15,False\n2017,18,True\n2018,22,True\n"
        "2019,27,True\n2020,31,False\n2021,38,True\n2022,45,True\n"
        "2023,52,True\n2024,60,True\n",
        encoding="utf-8",
    )
    dataset = load_dataset_csv(
        path, year_column="year", value_column="flow", inclusion_column="active"
    )
    assert dataset.imported_count == 10
    assert dataset.active_count == 8
    np.testing.assert_array_equal(dataset.years, [2015, 2017, 2018, 2019, 2021, 2022, 2023, 2024])
    with pytest.raises(ValueError, match="must differ"):
        load_dataset_csv(path, year_column="flow", value_column="flow")


@pytest.mark.parametrize(
    "changes",
    [
        {"family": "chi"},
        {"estimator": "gev"},
        {"return_periods": (1.0, 10.0)},
        {"plotting_position": "hyfran"},
        {"confidence_level": 1.0},
        {"n_bootstrap": 5},
        {"random_state": None},
        {"diagnostics": "yes"},
        {"n_bins": "5"},
        {"n_bins": 1},
    ],
)
def test_config_validates_settings(changes: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        AnalysisConfig(**{**_config().to_dict(), **changes})  # type: ignore[arg-type]


def test_config_dict_roundtrip_and_backward_compatibility() -> None:
    config = _config(intervals=True, compare=True)
    assert AnalysisConfig.from_dict(config.to_dict()) == config
    payload = config.to_dict()
    payload.pop("compare")
    assert AnalysisConfig.from_dict(payload).compare is False


def test_config_n_bins_is_recorded_only_when_explicit() -> None:
    default = _config()
    assert "n_bins" not in default.to_dict()
    explicit = _config(n_bins=5)
    assert explicit.to_dict()["n_bins"] == 5
    assert AnalysisConfig.from_dict(explicit.to_dict()) == explicit
    assert AnalysisConfig.from_dict(default.to_dict()) == default
    default_project = Project(dataset=_dataset(), config=default)
    explicit_project = Project(dataset=_dataset(), config=explicit)
    assert default_project.fingerprint() != explicit_project.fingerprint()


def test_run_project_records_explicit_bin_count() -> None:
    config = _config(estimator="mle", diagnostics=True, n_bins=5)
    result = run_project(Project(dataset=_dataset(), config=config))
    assert result.report.diagnostics is not None
    assert result.report.diagnostics["chi2"].n_bins == 5


def test_bootstrap_can_be_explicitly_off() -> None:
    config = AnalysisConfig(n_bootstrap=None)
    assert config.n_bootstrap is None
    assert json.loads(json.dumps(config.to_dict()))["n_bootstrap"] is None
    with pytest.raises(ValueError, match="require n_bootstrap"):
        AnalysisConfig(n_bootstrap=None, diagnostics=True)
    with pytest.raises(ValueError, match="require n_bootstrap"):
        AnalysisConfig(n_bootstrap=None, intervals=True)


def test_project_fingerprint_and_roundtrip(tmp_path: Path) -> None:
    project = Project(dataset=_dataset(), config=_config())
    same = Project(dataset=_dataset(), config=_config())
    assert project.schema_version == SCHEMA_VERSION
    assert project.fingerprint() == same.fingerprint()
    changed = Project(dataset=_dataset(), config=_config(estimator="mle"))
    assert project.fingerprint() != changed.fingerprint()

    target = tmp_path / "project.json"
    save_project(project, target)
    loaded = load_project(target)
    assert loaded.to_dict() == project.to_dict()
    assert loaded.fingerprint() == project.fingerprint()
    assert "notes" in json.loads(target.read_text(encoding="utf-8"))


def test_project_rejects_unknown_keys_and_schema() -> None:
    project = Project(dataset=_dataset(), config=_config())
    payload = project.to_dict()
    payload["surprise"] = 1
    with pytest.raises(ValueError, match="Unknown project keys"):
        Project.from_dict(payload)
    with pytest.raises(ValueError, match="schema version"):
        Project(dataset=_dataset(), config=_config(), schema_version=99)


def test_run_project_uses_stored_settings() -> None:
    config = _config(estimator="mle", diagnostics=True, intervals=True, compare=True)
    project = Project(dataset=_dataset(), config=config)
    result = run_project(project)
    direct = fit_distribution(VALUES, "gumbel", "mle")
    np.testing.assert_allclose(
        result.report.return_periods["quantile"].to_numpy(),
        return_period_table(direct, config.return_periods)["quantile"].to_numpy(),
        rtol=1e-12,
    )
    assert result.report.diagnostics is not None
    assert result.report.quantile_intervals is not None
    assert result.report.distribution_comparison is not None
    assert result.fingerprint == project.fingerprint()


def test_cli_save_and_run_project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = tmp_path / "series.csv"
    csv.write_text("year,flow\n" + "\n".join(
        f"{y},{v}" for y, v in zip(YEARS, VALUES)
    ) + "\n", encoding="utf-8")
    saved = tmp_path / "project.json"
    code = main([
        str(csv), "--year-column", "year", "--value-column", "flow",
        "--estimator", "mle", "--return-periods", "10", "100",
        "--save-project", str(saved), "--json",
    ])
    assert code == 0
    first = json.loads(capsys.readouterr().out)
    assert first["project"]["config"]["estimator"] == "mle"
    assert first["project"]["config"]["return_periods"] == [10.0, 100.0]

    code = main(["--project", str(saved), "--json"])
    assert code == 0
    second = json.loads(capsys.readouterr().out)
    assert second["project"]["fingerprint"] == first["project"]["fingerprint"]
    assert len(second["return_periods"]) == 2


def test_cli_project_rejects_conflicting_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = tmp_path / "project.json"
    save_project(Project(dataset=_dataset(), config=_config()), saved)
    with pytest.raises(SystemExit) as excinfo:
        main(["--project", str(saved), "--estimator", "mle"])
    assert excinfo.value.code == 2
    assert "analysis options are not allowed" in capsys.readouterr().err


def test_cli_stdin_with_year_column(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import sys

    monkeypatch.setattr(
        sys, "stdin",
        io.StringIO("year,flow\n2010,10\n2011,20\n2012,30\n2013,40\n2014,50\n"),
    )
    code = main([
        "analyze", "-", "-c", "flow", "--year-column", "year", "-j",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"]["active_count"] == 5
    assert payload["dataset"]["name"] == "stdin"


def test_cli_project_rejects_analysis_options_for_all_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = tmp_path / "project.json"
    save_project(Project(dataset=_dataset(), config=_config()), saved)
    for argv in (
        ["select", "--project", str(saved), "--estimator", "mle"],
        ["compare", "--project", str(saved), "-e", "mle"],
        ["plot", "--project", str(saved), "--estimator", "mle"],
        ["analyze", "--project", str(saved), "extra.csv"],
        ["analyze", "--project", str(saved), "--save-project", str(tmp_path / "x.json")],
    ):
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2
        assert "analysis options are not allowed" in capsys.readouterr().err


def test_cli_malformed_project_is_a_data_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    assert main(["--project", str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err


def test_load_project_rejects_non_object_and_missing_keys(tmp_path: Path) -> None:
    for name, payload in (
        ("list.json", "[]"),
        ("string.json", '"text"'),
        ("null.json", "null"),
        ("missing.json", "{}"),
    ):
        path = tmp_path / name
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            load_project(path)


def test_dataset_and_config_from_dict_validate_nested_payloads() -> None:
    for payload in ([], "text", None):
        with pytest.raises(ValueError, match="dataset must be a JSON object"):
            HydrologicalDataset.from_dict(payload)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Missing dataset keys"):
        HydrologicalDataset.from_dict({})
    with pytest.raises(ValueError, match="Invalid dataset payload"):
        HydrologicalDataset.from_dict(
            {
                "years": [2000, 2001, 2002],
                "values": [1.0, "bad", 3.0],
                "imported_count": 3,
                "active_count": 3,
            }
        )

    for payload in ([], "text", None):
        with pytest.raises(ValueError, match="config must be a JSON object"):
            AnalysisConfig.from_dict(payload)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid config payload"):
        AnalysisConfig.from_dict({"return_periods": "nope"})
    with pytest.raises(ValueError, match="Unknown config keys"):
        AnalysisConfig.from_dict({"surprise": 1})


def test_project_from_dict_rejects_nested_and_type_errors() -> None:
    project = Project(dataset=_dataset(), config=_config())
    payload = project.to_dict()
    for key, value, message in (
        ("dataset", [], "dataset must be a JSON object"),
        ("config", "bad", "config must be a JSON object"),
        ("notes", ["ok", 3], "list of strings"),
        ("notes", "not-a-list", "list of strings"),
        ("engine_version", "", "non-empty string"),
        ("schema_version", True, "integer"),
    ):
        broken = dict(payload)
        broken[key] = value
        with pytest.raises(ValueError, match=message):
            Project.from_dict(broken)


def test_hydrological_dataset_field_type_validation() -> None:
    with pytest.raises(TypeError, match="name must be a string"):
        HydrologicalDataset(
            years=YEARS, values=VALUES, name=123,  # type: ignore[arg-type]
            imported_count=10, active_count=10,
        )
    with pytest.raises(TypeError, match="imported_count must be an integer"):
        HydrologicalDataset(
            years=YEARS, values=VALUES, imported_count=True,
            active_count=10,
        )
    with pytest.raises(TypeError, match="years_provided must be a boolean"):
        HydrologicalDataset(
            years=YEARS, values=VALUES, imported_count=10, active_count=10,
            years_provided="yes",  # type: ignore[arg-type]
        )


def test_malformed_project_json_is_reported_clearly(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed project JSON"):
        load_project(path)


def test_engine_version_mismatch_warns_and_replays_with_running_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = Project(dataset=_dataset(), config=_config())
    payload = original.to_dict()
    payload["engine_version"] = "0.0.1-old"
    path = tmp_path / "old.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.warns(UserWarning, match="engine_version"):
        loaded = load_project(path)
    assert loaded.engine_version == ENGINE_VERSION
    assert loaded.fingerprint() == original.fingerprint()
    assert any(
        "0.0.1-old" in note and repr(ENGINE_VERSION) in note
        for note in loaded.notes
    )
    assert loaded.to_dict()["engine_version"] == ENGINE_VERSION

    assert main(["project", "show", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Notes:" in out
    assert "0.0.1-old" in out
