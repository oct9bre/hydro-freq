"""Compare Hydro-Freq results with a recorded external reference (e.g. HYFRAN).

Follows the order in ``TESTING.md``: active sample size, mean/std, parameters,
quantiles, then uncertainty.  No claim of compatibility is made unless the
sample, estimator, return periods and uncertainty method are actually matched.
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from hydro_freq.analysis import return_period_table
from hydro_freq.data import validate_ams
from hydro_freq.estimation.gev import fit_gev
from hydro_freq.style import Style

# Bundled as package data so `hydro-freq hyfran` also works after pip install.
DEFAULT_REFERENCE = files("hydro_freq").joinpath("data", "hyfran_reference.json")


def _rounding_tolerance(values: np.ndarray) -> np.ndarray:
    """Half a unit in the last digit of a 3-significant-figure value."""
    magnitude = np.floor(np.log10(np.abs(values)))
    return 0.5 * 10.0 ** (magnitude - 2.0)


def _validate_reference(
    reference: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate the reference JSON structure and return its numeric arrays."""
    if not isinstance(reference, dict):
        raise ValueError("HYFRAN reference must be a JSON object.")
    required = ("ams", "return_periods_years", "hyfran_quantiles_mm")
    missing = [key for key in required if key not in reference]
    if missing:
        raise ValueError(
            "HYFRAN reference is missing required key(s): "
            + ", ".join(missing)
            + "."
        )
    values = validate_ams(reference["ams"], label="reference AMS")
    try:
        raw_periods = np.asarray(reference["return_periods_years"], dtype=float)
        raw_quantiles = np.asarray(reference["hyfran_quantiles_mm"], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reference return periods and quantiles must be numeric sequences."
        ) from exc
    if raw_periods.ndim != 1 or raw_periods.size == 0:
        raise ValueError(
            "reference return_periods_years must be a non-empty 1-D sequence."
        )
    if raw_quantiles.ndim != 1 or raw_quantiles.shape != raw_periods.shape:
        raise ValueError("return periods and reference quantiles must align.")
    if not np.all(np.isfinite(raw_periods)) or not np.all(raw_periods > 1.0):
        raise ValueError(
            "reference return periods must be finite and greater than 1."
        )
    if not np.all(np.isfinite(raw_quantiles)):
        raise ValueError("reference quantiles must be finite.")
    order = np.argsort(raw_periods)
    return values, raw_periods[order], raw_quantiles[order]


def compare_hyfran_reference(
    reference: dict[str, Any], *, estimator: str = "mle"
) -> dict[str, Any]:
    """Fit GEV to the reference AMS and compare quantiles with the reference.

    Parameters
    ----------
    reference:
        Parsed JSON with ``ams``, counts, ``return_periods_years`` and
        ``hyfran_quantiles_mm``.
    estimator:
        Named GEV estimator to use.  The default ``mle`` is a choice made by
        this tool, not a claim about the reference software's estimator.

    Returns
    -------
    dict
        Structured comparison including per-period differences and rounding
        tolerances.  ``uncertainty_compared`` is False unless the reference
        supplies a confidence level and method.
    """
    values, periods, reference_q = _validate_reference(reference)
    fit = fit_gev(values, estimator)

    ours = return_period_table(fit, periods)["quantile"].to_numpy()
    tolerance = _rounding_tolerance(reference_q)
    differences = ours - reference_q

    notes: list[str] = []
    if str(reference.get("hyfran_estimator", "unknown")).startswith("unknown"):
        notes.append(
            "The reference estimator was not recorded. Agreement with GEV MLE "
            "is evidence, not confirmation, of the estimator used."
        )
    if reference.get("sample_note"):
        notes.append(str(reference["sample_note"]))
    uncertainty_available = (
        reference.get("confidence_level") is not None
        and reference.get("uncertainty_method") is not None
    )
    if not uncertainty_available:
        notes.append(
            "No reference confidence level or uncertainty method was supplied; "
            "uncertainty was not compared."
        )

    return {
        "distribution": "gev",
        "estimator": estimator,
        "n_observed": values.size,
        "imported_count": reference.get("imported_count"),
        "active_count": reference.get("active_count"),
        "mean": float(np.mean(values)),
        "std_ddof1": float(np.std(values, ddof=1)),
        "loc": fit.loc,
        "scale": fit.scale,
        "shape": fit.shape,
        "maximised_log_likelihood": fit.log_likelihood,
        "return_periods_years": periods.tolist(),
        "reference_quantiles": reference_q.tolist(),
        "hydro_freq_quantiles": ours.tolist(),
        "differences": differences.tolist(),
        "rounding_tolerances": tolerance.tolist(),
        "all_within_rounding": bool(np.all(np.abs(differences) <= tolerance)),
        "max_abs_difference": float(np.max(np.abs(differences))),
        "uncertainty_compared": uncertainty_available,
        "notes": notes,
    }


def format_comparison(
    result: dict[str, Any], *, style: Style | None = None, width: int = 80
) -> str:
    """Render a structured comparison in the TESTING.md order."""
    lines = [
        "HYFRAN / reference comparison (order: sample, moments, parameters, quantiles, uncertainty)",
        f"Distribution: {result['distribution']}   estimator: {result['estimator']}",
        "",
        "1. Sample",
        f"   observed={result['n_observed']}  imported={result['imported_count']}  "
        f"active={result['active_count']}",
        "",
        "2. Moments",
        f"   mean={result['mean']:.6g}  std(ddof=1)={result['std_ddof1']:.6g}",
        "",
        "3. Parameters",
        f"   loc={result['loc']:.6g}  scale={result['scale']:.6g}  "
        f"xi={result['shape']:.6g}",
        "",
        "4. Quantiles",
        f"   {'T':>7} {'reference':>12} {'hydro-freq':>12} {'diff':>10} {'tol':>8}",
    ]
    for period, reference, ours, diff, tol in zip(
        result["return_periods_years"],
        result["reference_quantiles"],
        result["hydro_freq_quantiles"],
        result["differences"],
        result["rounding_tolerances"],
    ):
        lines.append(
            f"   {period:>7.0f} {reference:>12.4g} {ours:>12.4g} "
            f"{diff:>+10.4g} {tol:>8.3g}"
        )
    lines.append(
        f"   all within reported rounding: {result['all_within_rounding']}  "
        f"(max |diff| = {result['max_abs_difference']:.4g})"
    )
    lines.append("")
    lines.append("5. Uncertainty")
    lines.append(
        "   compared" if result["uncertainty_compared"] else "   not compared (settings missing)"
    )
    if result["notes"]:
        lines.append("")
        lines.append("Notes:")
        lines.extend(f"  - {note}" for note in result["notes"])

    s = style if style is not None else Style.plain()
    styled: list[str] = []
    for index, line in enumerate(lines):
        if index == 0:
            styled.append(s.title(line))
        elif line == "Notes:" or (
            len(line) > 2 and line[0].isdigit() and line[1:3] == ". "
        ):
            styled.append(s.section(line))
        elif line.lstrip().startswith("- "):
            styled.append(s.warn(line))
        else:
            styled.append(line)
    return "\n".join(styled)


def main(argv: list[str] | None = None) -> int:
    """Run the comparison from the command line."""
    parser = argparse.ArgumentParser(
        prog="hydro-freq-compare", description="Compare with a recorded HYFRAN result"
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--estimator", choices=["mom", "mle", "pwm"], default="mle")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        try:
            reference = json.loads(args.reference.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed HYFRAN reference JSON: {exc}") from exc
        if not isinstance(reference, dict):
            raise ValueError("HYFRAN reference must be a JSON object.")
        result = compare_hyfran_reference(reference, estimator=args.estimator)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")

    print(json.dumps(result, indent=2) if args.json else format_comparison(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
