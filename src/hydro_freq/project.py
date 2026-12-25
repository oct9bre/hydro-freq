"""Reproducible analysis projects: datasets, configurations and saved runs.

This layer does not implement statistics.  It records exactly which data and
settings were used, calls the existing engine, and can save/load a versioned
JSON project so an analysis can be reproduced later.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hydro_freq._bootstrap import validate_bootstrap_settings
from hydro_freq.analysis import (
    DEFAULT_RETURN_PERIODS,
    return_period_table,
    validate_return_periods,
)
from hydro_freq.comparison import compare_distributions
from hydro_freq.data import (
    AMSData,
    _ams_data_from_frame,
    _inclusion_mask,
    _resolve_column,
    read_csv_frame,
    validate_ams,
)
from hydro_freq.diagnostics import GOFResult, goodness_of_fit
from hydro_freq.distributions import available_families
from hydro_freq.estimation import ESTIMATORS, Fit, fit_distribution
from hydro_freq.plotting_positions import (
    PLOTTING_POSITION_FORMULAS,
    plotting_positions,
)
from hydro_freq.report import AnalysisReport, build_report
from hydro_freq.uncertainty import BootstrapCIResult, bootstrap_quantile_intervals

SCHEMA_VERSION = 1

try:
    ENGINE_VERSION = version("hydro-freq")
except PackageNotFoundError:  # running from source without installation
    ENGINE_VERSION = "0.1.0+source"


def _validate_years(years: Any, n: int) -> np.ndarray:
    arr = np.asarray(years)
    if arr.ndim != 1 or arr.size != n:
        raise ValueError("years must be a 1-D array matching the values length.")
    if not np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_):
        raise TypeError("years must contain integers.")
    if np.unique(arr).size != n:
        raise ValueError("years must be unique.")
    if n > 1 and not np.all(np.diff(arr) > 0):
        raise ValueError("years must be strictly increasing.")
    return arr.astype(int, copy=True)


@dataclass(frozen=True)
class HydrologicalDataset:
    """An AMS with chronological years and metadata."""

    years: np.ndarray
    values: np.ndarray
    name: str | None = None
    units: str | None = None
    period: str | None = None
    source: str | None = None
    imported_count: int = 0
    active_count: int = 0
    years_provided: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", validate_ams(self.values, label="values"))
        object.__setattr__(
            self, "years", _validate_years(self.years, self.values.size)
        )
        if self.active_count <= 0 or self.active_count != self.values.size:
            raise ValueError("active_count must equal the number of observations.")
        if self.imported_count < self.active_count:
            raise ValueError("imported_count cannot be less than active_count.")

    @property
    def excluded_count(self) -> int:
        return self.imported_count - self.active_count

    @classmethod
    def from_ams_data(
        cls, data: AMSData, years: Any = None
    ) -> "HydrologicalDataset":
        """Build a dataset from an existing AMSData, optionally with real years."""
        provided = years is not None
        year_values = years if provided else np.arange(1, data.values.size + 1)
        return cls(
            years=year_values,
            values=data.values,
            name=data.name,
            units=data.units,
            period=data.period,
            source=data.source,
            imported_count=data.imported_count,
            active_count=data.active_count,
            years_provided=provided,
        )

    def to_ams_data(self) -> AMSData:
        return AMSData(
            values=self.values,
            name=self.name,
            units=self.units,
            period=self.period,
            source=self.source,
            imported_count=self.imported_count,
            active_count=self.active_count,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "years": self.years.tolist(),
            "values": self.values.tolist(),
            "name": self.name,
            "units": self.units,
            "period": self.period,
            "source": self.source,
            "imported_count": self.imported_count,
            "active_count": self.active_count,
            "years_provided": self.years_provided,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HydrologicalDataset":
        return cls(**payload)


def load_dataset_csv(
    path: Any,
    *,
    year_column: Any,
    value_column: Any,
    inclusion_column: Any = None,
    active_marker: Any = None,
    inactive_marker: Any = None,
    name: str | None = None,
    units: str | None = None,
    period: str | None = None,
    source: str | None = None,
) -> HydrologicalDataset:
    """Load a year-aware AMS from CSV with explicit column selection."""
    frame, stem = read_csv_frame(path)
    data = _ams_data_from_frame(
        frame,
        stem,
        value_column=value_column,
        inclusion_column=inclusion_column,
        active_marker=active_marker,
        inactive_marker=inactive_marker,
        name=name,
        units=units,
        period=period,
        source=source,
    )
    resolved_year = _resolve_column(frame, year_column, "Year")
    if resolved_year == data.value_column:
        raise ValueError("year_column must differ from value_column.")
    years_all = frame[resolved_year].to_numpy()
    if data.inclusion_column is not None:
        mask = _inclusion_mask(
            frame[data.inclusion_column],
            active_marker,
            inactive_marker,
            "Inclusion",
        )
        years = years_all[mask]
    else:
        years = years_all
    return HydrologicalDataset.from_ams_data(data, years=years)


@dataclass(frozen=True)
class AnalysisConfig:
    """Every setting that affects an analysis, with explicit validation."""

    family: str = "gumbel"
    estimator: str = "mom"
    return_periods: tuple[float, ...] = DEFAULT_RETURN_PERIODS
    plotting_position: str | None = None
    confidence_level: float = 0.95
    n_bootstrap: int | None = 1000
    random_state: int = 0
    diagnostics: bool = False
    intervals: bool = False
    compare: bool = False
    n_bins: int | None = None

    def __post_init__(self) -> None:
        if self.family not in available_families():
            raise ValueError(
                f"Unknown family {self.family!r}; choose from {available_families()}."
            )
        if self.estimator not in ESTIMATORS:
            raise ValueError(
                f"Unknown estimator {self.estimator!r}; choose from {sorted(ESTIMATORS)}."
            )
        periods = validate_return_periods(list(self.return_periods))
        object.__setattr__(self, "return_periods", tuple(float(p) for p in periods))
        if self.plotting_position is not None:
            if self.plotting_position not in PLOTTING_POSITION_FORMULAS:
                raise ValueError(
                    f"Unknown plotting position {self.plotting_position!r}."
                )
        level = np.asarray(self.confidence_level, dtype=float)
        if level.ndim != 0 or not np.isfinite(level) or not 0.0 < level < 1.0:
            raise ValueError("confidence_level must be finite and between 0 and 1.")
        object.__setattr__(self, "confidence_level", float(level))
        if self.n_bootstrap is not None:
            validate_bootstrap_settings(self.n_bootstrap, self.random_state)
        elif self.diagnostics or self.intervals:
            raise ValueError(
                "diagnostics and intervals require n_bootstrap; "
                "give an explicit integer of at least 100."
            )
        for name in ("diagnostics", "intervals", "compare"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        if self.n_bins is not None:
            if isinstance(self.n_bins, bool) or not isinstance(self.n_bins, int):
                raise TypeError("n_bins must be an integer or None.")
            if self.n_bins < 2:
                raise ValueError("n_bins must be at least 2.")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "family": self.family,
            "estimator": self.estimator,
            "return_periods": list(self.return_periods),
            "plotting_position": self.plotting_position,
            "confidence_level": self.confidence_level,
            "n_bootstrap": self.n_bootstrap,
            "random_state": self.random_state,
            "diagnostics": self.diagnostics,
            "intervals": self.intervals,
            "compare": self.compare,
        }
        # Omit the default so older projects keep their original fingerprint.
        if self.n_bins is not None:
            payload["n_bins"] = self.n_bins
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnalysisConfig":
        values = dict(payload)
        values.setdefault("compare", False)  # older project files
        return cls(**values)


@dataclass(frozen=True)
class Project:
    """A dataset plus the exact configuration used to analyse it."""

    dataset: HydrologicalDataset
    config: AnalysisConfig
    schema_version: int = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project schema version {self.schema_version}; "
                f"expected {SCHEMA_VERSION}."
            )

    def fingerprint(self) -> str:
        """SHA-256 over canonical JSON of the data, settings and engine version."""
        payload = {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "dataset": self.dataset.to_dict(),
            "config": self.config.to_dict(),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "dataset": self.dataset.to_dict(),
            "config": self.config.to_dict(),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Project":
        expected = {
            "schema_version", "engine_version", "dataset", "config", "notes"
        }
        unknown = set(payload) - expected
        if unknown:
            raise ValueError(f"Unknown project keys: {sorted(unknown)}.")
        missing = expected - set(payload)
        if missing:
            raise ValueError(f"Missing project keys: {sorted(missing)}.")
        return cls(
            schema_version=payload["schema_version"],
            engine_version=payload["engine_version"],
            dataset=HydrologicalDataset.from_dict(payload["dataset"]),
            config=AnalysisConfig.from_dict(payload["config"]),
            notes=list(payload.get("notes", [])),
        )


@dataclass(frozen=True)
class AnalysisResult:
    """The engine results together with the project and its fingerprint."""

    project: Project
    fit: Fit
    report: AnalysisReport
    fingerprint: str
    diagnostics: dict[str, GOFResult] | None
    intervals: BootstrapCIResult | None


def run_project(project: Project) -> AnalysisResult:
    """Run the existing engine using exactly the settings stored in ``project``."""
    config = project.config
    data = project.dataset
    fit = fit_distribution(data.values, config.family, config.estimator)
    diagnostics = (
        goodness_of_fit(
            data.values,
            fit,
            n_bootstrap=config.n_bootstrap,
            random_state=config.random_state,
            n_bins=config.n_bins,
        )
        if config.diagnostics
        else None
    )
    intervals = (
        bootstrap_quantile_intervals(
            fit,
            config.return_periods,
            confidence_level=config.confidence_level,
            n_bootstrap=config.n_bootstrap,
            random_state=config.random_state,
        )
        if config.intervals
        else None
    )
    report = build_report(
        data.to_ams_data(),
        fit,
        return_periods=config.return_periods,
        plotting_position_method=config.plotting_position,
        diagnostics_results=diagnostics,
        quantile_intervals=intervals,
        distribution_comparison=(
            compare_distributions(data.values, estimator=config.estimator)
            if config.compare
            else None
        ),
    )
    return AnalysisResult(
        project=project,
        fit=fit,
        report=report,
        fingerprint=project.fingerprint(),
        diagnostics=diagnostics,
        intervals=intervals,
    )


def save_project(project: Project, path: str | Path) -> None:
    """Write a project to versioned JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(project.to_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_project(path: str | Path) -> Project:
    """Read and validate a project from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Project JSON must be an object.")
    try:
        return Project.from_dict(payload)
    except KeyError as exc:
        raise ValueError(f"Malformed project JSON: missing key {exc}.") from exc
