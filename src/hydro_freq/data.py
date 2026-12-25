"""Annual maximum series (AMS) validation and CSV input.

This module contains no statistical formulas: it only checks that the input is
a usable one-dimensional sample and, for CSV files, that column selection and
active/inclusion markers are explicit.  Invalid observations are never dropped
silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO, Sequence

import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 3

CSVSource = str | Path | IO[str]


def read_csv_frame(source: CSVSource) -> tuple[pd.DataFrame, str]:
    """Read a CSV path or file-like object, returning the frame and a name."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        return pd.read_csv(path, skip_blank_lines=False), path.stem
    frame = pd.read_csv(source, skip_blank_lines=False)
    stem = Path(str(getattr(source, "name", "stdin"))).stem
    return frame, stem or "stdin"


@dataclass(frozen=True)
class AMSData:
    """A validated AMS together with optional metadata and row-count bookkeeping."""

    values: np.ndarray
    name: str | None = None
    units: str | None = None
    period: str | None = None
    source: str | None = None
    value_column: str | None = None
    inclusion_column: str | None = None
    imported_count: int = 0
    active_count: int = 0

    @property
    def excluded_count(self) -> int:
        """Rows excluded by an explicit inclusion column (never inferred)."""
        return self.imported_count - self.active_count


def validate_ams(values: Sequence[Any], *, label: str = "AMS") -> np.ndarray:
    """Return ``values`` as a validated 1-D float array.

    The input must be one-dimensional, contain at least ``MIN_OBSERVATIONS``
    entries, have a real numeric dtype, and be finite.  An error is raised for
    any violation; no value is removed, imputed, or replaced.

    Parameters
    ----------
    values:
        One-dimensional sequence or array of observations.
    label:
        Name used in error messages (e.g. a CSV column name).

    Returns
    -------
    numpy.ndarray
        Float64 copy of the validated observations.
    """
    arr = np.asarray(values)

    if arr.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional; got {arr.ndim} dimension(s).")
    if arr.size < MIN_OBSERVATIONS:
        raise ValueError(
            f"{label} requires at least {MIN_OBSERVATIONS} observations; got {arr.size}."
        )
    if not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise TypeError(
            f"{label} must contain real numbers; got dtype {arr.dtype!r}. "
            "Convert values explicitly before calling validate_ams."
        )

    out = arr.astype(float, copy=True)
    if not np.all(np.isfinite(out)):
        bad = np.flatnonzero(~np.isfinite(out)).tolist()
        raise ValueError(f"{label} contains NaN or infinite values at indices {bad}.")
    return out


def _numeric_data_columns(frame: pd.DataFrame) -> list[Any]:
    """Column labels with a real numeric dtype (boolean columns are excluded)."""
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
        and not pd.api.types.is_bool_dtype(frame[column])
    ]


def _resolve_column(frame: pd.DataFrame, column: Any, role: str) -> Any | None:
    """Resolve a column label (string) or positional index (integer)."""
    if column is None:
        return None
    if isinstance(column, str) and column in frame.columns:
        return column
    if isinstance(column, int) and not isinstance(column, bool):
        if 0 <= column < len(frame.columns):
            return frame.columns[column]
    available = list(frame.columns)
    raise ValueError(
        f"{role} column {column!r} was not found. Available columns: {available}."
    )


def _inclusion_mask(
    series: pd.Series,
    active_marker: Any | None,
    inactive_marker: Any | None,
    label: str,
) -> np.ndarray:
    """Translate an explicit inclusion column into a boolean active mask.

    Without explicit markers, boolean columns use True/False and numeric
    columns accept only 1/0.  Anything else requires the caller to state both
    markers, so exclusions are never inferred from unknown values.
    """
    if active_marker is None and inactive_marker is None:
        if pd.api.types.is_bool_dtype(series):
            if series.isna().any():
                raise ValueError(f"{label} column contains missing values.")
            return series.to_numpy(dtype=bool)
        if pd.api.types.is_numeric_dtype(series):
            values = series.to_numpy()
            if not np.isin(values, [0, 1]).all():
                raise ValueError(
                    f"{label} column must contain only 1 (active) and 0 (inactive), "
                    "or both active_marker and inactive_marker must be given."
                )
            return values == 1
        raise TypeError(
            f"{label} column is neither boolean nor 0/1 numeric; provide both "
            "active_marker and inactive_marker to define it explicitly."
        )

    if active_marker is None or inactive_marker is None:
        raise ValueError("active_marker and inactive_marker must be supplied together.")
    if active_marker == inactive_marker:
        raise ValueError("active_marker and inactive_marker must differ.")

    text = series.astype(str)
    active_mask = text == str(active_marker)
    inactive_mask = text == str(inactive_marker)
    known = active_mask | inactive_mask
    if not known.all():
        unknown = sorted(set(text[~known].tolist()))
        raise ValueError(
            f"{label} column has unrecognised values {unknown}; expected "
            f"{active_marker!r} (active) or {inactive_marker!r} (inactive)."
        )
    return active_mask.to_numpy()


def _ams_data_from_frame(
    frame: pd.DataFrame,
    stem: str,
    *,
    value_column: Any = None,
    inclusion_column: Any = None,
    active_marker: Any = None,
    inactive_marker: Any = None,
    name: str | None = None,
    units: str | None = None,
    period: str | None = None,
    source: str | None = None,
) -> AMSData:
    """Build validated :class:`AMSData` from an already parsed CSV frame."""
    resolved_value = _resolve_column(frame, value_column, "Value")
    if resolved_value is None:
        numeric = _numeric_data_columns(frame)
        if len(numeric) != 1:
            raise ValueError(
                f"CSV has {len(numeric)} numeric columns {numeric}; specify "
                "value_column explicitly."
            )
        resolved_value = numeric[0]

    resolved_inclusion = _resolve_column(frame, inclusion_column, "Inclusion")
    if resolved_inclusion is not None and resolved_inclusion == resolved_value:
        raise ValueError("inclusion_column must differ from value_column.")

    imported_count = len(frame)
    if resolved_inclusion is None:
        selected = frame[resolved_value]
        active_count = imported_count
    else:
        mask = _inclusion_mask(
            frame[resolved_inclusion],
            active_marker,
            inactive_marker,
            "Inclusion",
        )
        selected = frame.loc[mask, resolved_value]
        active_count = int(mask.sum())

    values = validate_ams(
        selected.to_numpy(), label=f"AMS column {resolved_value!r}"
    )

    return AMSData(
        values=values,
        name=name if name is not None else stem,
        units=units,
        period=period,
        source=source,
        value_column=str(resolved_value),
        inclusion_column=(
            str(resolved_inclusion) if resolved_inclusion is not None else None
        ),
        imported_count=imported_count,
        active_count=active_count,
    )


def load_ams_csv(
    path: CSVSource,
    *,
    value_column: Any = None,
    inclusion_column: Any = None,
    active_marker: Any = None,
    inactive_marker: Any = None,
    name: str | None = None,
    units: str | None = None,
    period: str | None = None,
    source: str | None = None,
) -> AMSData:
    """Load an AMS from a CSV file with explicit column and inclusion choices.

    ``value_column`` is required unless the file has exactly one numeric
    column; boolean columns are not treated as candidate values.  If
    ``inclusion_column`` is supplied, only rows it marks active are fitted,
    and both imported and active counts are reported.  No selection is
    inferred from missing values or from column names.

    Parameters
    ----------
    path:
        Path to a CSV file with a header row.
    value_column:
        Column label (string) or zero-based positional index of observations.
    inclusion_column:
        Optional column label/index marking active rows.
    active_marker, inactive_marker:
        Explicit tokens for a non-boolean, non-0/1 inclusion column.
    name, units, period, source:
        Optional metadata. ``name`` defaults to the file stem.

    Returns
    -------
    AMSData
        Validated active values plus metadata and count bookkeeping.
    """
    frame, stem = read_csv_frame(path)
    return _ams_data_from_frame(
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
