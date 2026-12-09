"""Guard the shared-constants/validators layering between distributions."""

from __future__ import annotations

import ast
from pathlib import Path

from hydro_freq import constants
from hydro_freq.distributions import base as distribution_base
from hydro_freq.distributions import gev as gev_distribution
from hydro_freq.distributions import gumbel as gumbel_distribution
from hydro_freq.estimation import gev as gev_estimation
from hydro_freq.estimation import gumbel as gumbel_estimation


def _gumbel_imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and "gumbel" in node.module
        ):
            names.update(alias.name for alias in node.names)
    return names


def test_gev_modules_do_not_import_gumbel() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "hydro_freq"
    for relative_path in ("estimation/gev.py", "distributions/gev.py"):
        assert _gumbel_imported_names(root / relative_path) == set(), relative_path


def test_gumbel_public_functions_are_the_shared_core() -> None:
    pairs = (
        (gumbel_distribution.cdf, distribution_base.gumbel_cdf),
        (gumbel_distribution.sf, distribution_base.gumbel_sf),
        (gumbel_distribution.ppf, distribution_base.gumbel_ppf),
        (gumbel_distribution.isf, distribution_base.gumbel_isf),
    )
    for public, core in pairs:
        assert public is core


def test_shared_constant_is_the_same_object() -> None:
    assert gumbel_estimation.EULER_GAMMA is constants.EULER_GAMMA
    assert gev_estimation.EULER_GAMMA is constants.EULER_GAMMA
    assert constants.EULER_GAMMA == 0.5772156649015329


def test_shared_validators_are_the_same_functions() -> None:
    for module in (
        gumbel_distribution,
        gev_distribution,
        gumbel_estimation,
        gev_estimation,
    ):
        assert module.validate_parameters is distribution_base.validate_parameters
    assert (
        gumbel_distribution.validate_probabilities
        is distribution_base.validate_probabilities
    )
    assert (
        gev_distribution.validate_probabilities
        is distribution_base.validate_probabilities
    )
