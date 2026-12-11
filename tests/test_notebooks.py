"""Keep the tutorial notebooks executable.

The notebooks are the onboarding path for new users, so a silently broken cell
is a documentation bug.  These tests run every notebook in order with a fresh
namespace and check that no cell raises.  Execution uses the dependency-free
runner in :mod:`notebook_runner` because nbformat/nbclient are not installed.
There are twelve notebooks, including the `my_data.csv` case study and the
sensitivity stress test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_runner import execute_notebook, load_notebook  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = REPO / "notebooks"

EXPECTED = (
    "00_quickstart",
    "01_your_data",
    "02_estimators",
    "03_distributions",
    "04_return_periods_uncertainty",
    "05_goodness_of_fit",
    "06_model_selection",
    "07_projects_reproducibility",
    "08_hyfran_validation",
    "09_recipe_book",
    "10_case_study_my_data",
    "11_sensitivity",
)


def _paths() -> list[Path]:
    return [NOTEBOOK_DIR / f"{name}.ipynb" for name in EXPECTED]


def test_all_expected_notebooks_exist() -> None:
    # Extra personal/scratch notebooks are allowed; only the course must be complete.
    present = {path.name for path in NOTEBOOK_DIR.glob("*.ipynb")}
    missing = {f"{name}.ipynb" for name in EXPECTED} - present
    assert not missing, f"Missing tutorial notebooks: {sorted(missing)}"


def test_sample_data_files_exist() -> None:
    assert (NOTEBOOK_DIR / "sample_data.csv").is_file()
    assert (NOTEBOOK_DIR / "sample_data_with_flags.csv").is_file()


@pytest.mark.parametrize("path", _paths(), ids=EXPECTED)
def test_notebook_runs_without_errors(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    notebook = load_notebook(path)
    execute_notebook(notebook)

    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells, f"{path.name} has no code cells"
    assert all(
        cell["execution_count"] is not None for cell in code_cells
    ), f"{path.name} has an unexecuted code cell"
    assert all(
        output["output_type"] != "error"
        for cell in code_cells
        for output in cell["outputs"]
    ), f"{path.name} contains an error output"
    assert any(
        cell["outputs"] for cell in code_cells
    ), f"{path.name} produced no visible output"


def test_saved_notebooks_carry_outputs() -> None:
    for path in _paths():
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        assert any(
            cell["outputs"] for cell in code_cells
        ), f"{path.name} was saved without outputs"
