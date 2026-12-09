"""Tests for AMS validation and CSV loading (stage 1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hydro_freq.data import AMSData, load_ams_csv, validate_ams


def test_validate_ams_returns_float_1d_copy() -> None:
    values = [120, 145, 132, 167]
    out = validate_ams(values)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.ndim == 1
    np.testing.assert_array_equal(out, np.array(values, dtype=float))
    out[0] = -999.0
    assert values[0] == 120  # input is not mutated


def test_validate_ams_accepts_numpy_and_tuple() -> None:
    np.testing.assert_array_equal(
        validate_ams(np.array([1.5, 2.5, 3.5])), [1.5, 2.5, 3.5]
    )
    np.testing.assert_array_equal(validate_ams((1, 2, 3, 4)), [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ([], ValueError),
        ([1.0, 2.0], ValueError),
        ([[1.0, 2.0], [3.0, 4.0]], ValueError),
        (["1", "2", "3"], TypeError),
        ([1.0, np.nan, 3.0], ValueError),
        ([1.0, np.inf, 3.0], ValueError),
        ([1.0, -np.inf, 3.0], ValueError),
        (None, ValueError),
    ],
)
def test_validate_ams_rejects_bad_input(values: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        validate_ams(values)


def _write_csv(tmp_path: Path, text: str, filename: str = "series.csv") -> Path:
    path = tmp_path / filename
    path.write_text(text, encoding="utf-8")
    return path


def test_load_csv_auto_selects_single_numeric_column(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path,
        "site,flow\nA,120\nA,145\nA,132\nA,167\n",
        "my_series.csv",
    )
    data = load_ams_csv(path)
    assert isinstance(data, AMSData)
    np.testing.assert_array_equal(data.values, [120, 145, 132, 167])
    assert data.name == "my_series"
    assert data.value_column == "flow"
    assert data.imported_count == 4
    assert data.active_count == 4
    assert data.excluded_count == 0


def test_load_csv_requires_value_column_when_ambiguous(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, "year,flow\n2001,120\n2002,145\n2003,132\n")
    with pytest.raises(ValueError, match="value_column"):
        load_ams_csv(path)
    data = load_ams_csv(path, value_column="flow")
    np.testing.assert_array_equal(data.values, [120, 145, 132])


def test_load_csv_rejects_missing_and_non_numeric_value_column(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, "site,flow\nA,120\nA,145\nA,132\n")
    with pytest.raises(ValueError, match="not found"):
        load_ams_csv(path, value_column="missing")
    with pytest.raises(TypeError, match="real numbers"):
        load_ams_csv(path, value_column="site")


def test_load_csv_boolean_inclusion_column(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path,
        "flow,active\n120,True\n145,False\n132,True\n167,True\n180,False\n",
    )
    data = load_ams_csv(path, inclusion_column="active")
    np.testing.assert_array_equal(data.values, [120, 132, 167])
    assert data.imported_count == 5
    assert data.active_count == 3
    assert data.excluded_count == 2
    assert data.inclusion_column == "active"


def test_load_csv_numeric_inclusion_column_needs_explicit_value(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path,
        "flow,flag\n120,1\n145,0\n132,1\n167,1\n",
    )
    with pytest.raises(ValueError, match="value_column"):
        load_ams_csv(path)
    data = load_ams_csv(path, value_column="flow", inclusion_column="flag")
    np.testing.assert_array_equal(data.values, [120, 132, 167])
    assert data.imported_count == 4
    assert data.active_count == 3


def test_load_csv_string_inclusion_requires_explicit_markers(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path,
        "flow,flag\n120,use\n145,skip\n132,use\n167,use\n",
    )
    with pytest.raises(TypeError, match="active_marker"):
        load_ams_csv(path, value_column="flow", inclusion_column="flag")
    data = load_ams_csv(
        path,
        value_column="flow",
        inclusion_column="flag",
        active_marker="use",
        inactive_marker="skip",
    )
    np.testing.assert_array_equal(data.values, [120, 132, 167])
    assert data.excluded_count == 1


def test_load_csv_unknown_inclusion_marker_is_an_error(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path,
        "flow,flag\n120,use\n145,maybe\n132,use\n167,use\n",
    )
    with pytest.raises(ValueError, match="unrecognised"):
        load_ams_csv(
            path,
            value_column="flow",
            inclusion_column="flag",
            active_marker="use",
            inactive_marker="skip",
        )


def test_load_csv_missing_value_in_active_row_is_an_error(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, "flow\n120\n145\n\n167\n")
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_ams_csv(path)


def test_load_csv_missing_value_in_inactive_row_is_explicitly_excluded(
    tmp_path: Path,
) -> None:
    path = _write_csv(
        tmp_path,
        "flow,active\n120,True\n145,False\n,False\n167,True\n180,True\n",
    )
    data = load_ams_csv(path, inclusion_column="active")
    np.testing.assert_array_equal(data.values, [120, 167, 180])
    assert data.imported_count == 5
    assert data.active_count == 3
    assert data.excluded_count == 2


def test_load_csv_metadata_and_positional_columns(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, "year,flow\n2001,120\n2002,145\n2003,132\n")
    data = load_ams_csv(
        path,
        value_column=1,
        name="River A",
        units="m3/s",
        period="2001-2003",
        source="gauge 12",
    )
    assert data.name == "River A"
    assert data.units == "m3/s"
    assert data.period == "2001-2003"
    assert data.source == "gauge 12"
    assert data.value_column == "flow"
