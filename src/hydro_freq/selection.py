"""Guided model-selection evidence for frequency analysis.

This module never chooses a distribution for the user.  It gathers comparable
evidence — information criteria, bootstrap-calibrated goodness-of-fit p-values
and tail behaviour — and records explicit caveats so the choice can be defended.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from hydro_freq._bootstrap import validate_bootstrap_settings
from hydro_freq.analysis import DEFAULT_RETURN_PERIODS, validate_return_periods
from hydro_freq.comparison import compare_distributions
from hydro_freq.data import validate_ams
from hydro_freq.distributions import available_families, ppf
from hydro_freq.estimation import fit_distribution, log_likelihood_for_fit
from hydro_freq.report import _FAMILY_LABELS, _METHOD_LABELS, _to_jsonable

COLUMNS = (
    "family", "n_parameters", "log_likelihood", "aic", "delta_aic",
    "bic", "delta_bic", "ks_statistic", "ks_p_value", "ad_statistic",
    "ad_p_value", "chi2_statistic", "chi2_p_value", "chi2_df",
    "chi2_n_bins", "chi2_low_expected_count", "shape", "longest_period",
    "longest_quantile", "n_successful", "n_failed",
)


@dataclass(frozen=True)
class SelectionResult:
    """Structured evidence and caveats for choosing a distribution."""

    rows: pd.DataFrame
    notes: list[str]
    settings: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(
            {
                "rows": self.rows,
                "notes": self.notes,
                "settings": self.settings,
            }
        )


def model_selection_report(
    values: Sequence[Any],
    *,
    estimator: str = "mle",
    n_bootstrap: int = 1000,
    random_state: int = 0,
    return_periods: Sequence[Any] | None = None,
    n_bins: int | None = None,
    name: str | None = None,
    units: str | None = None,
) -> SelectionResult:
    """Collect model-selection evidence without making the decision.

    Information criteria are filled only for MLE, so all families are compared
    with the same estimator and sample.  KS/AD/chi-square p-values use parametric
    bootstrap with refitting and an explicit seed.  Chi-square uses equal-
    probability bins; ``n_bins`` is the explicit bin count (``None`` = default).
    ``name`` and ``units`` are dataset metadata; they label the report and are
    recorded in ``settings`` but never affect the calculations.
    """
    x = validate_ams(values, label="values")
    validate_bootstrap_settings(n_bootstrap, random_state)
    periods = np.sort(validate_return_periods(return_periods))
    longest = float(periods[-1])

    comparison = compare_distributions(x, estimator=estimator)
    rows: list[dict[str, Any]] = []
    failed_gof: list[str] = []

    for family in available_families():
        fit = fit_distribution(x, family, estimator)
        loglik = log_likelihood_for_fit(x, fit)
        table = comparison.loc[comparison["family"] == family].iloc[0]
        maximised = estimator == "mle" and fit.log_likelihood is not None
        k = fit.n_parameters
        aic = 2 * k - 2 * loglik if maximised else None
        bic = k * np.log(x.size) - 2 * loglik if maximised else None
        quantile = ppf(
            1.0 - 1.0 / longest, fit.loc, fit.scale, fit.shape, family=family
        )

        from hydro_freq.diagnostics import goodness_of_fit

        try:
            gof = goodness_of_fit(
                x,
                fit,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                n_bins=n_bins,
            )
            ks = gof["ks"]
            ad = gof["anderson_darling"]
            chi = gof["chi2"]
            gof_values: dict[str, Any] = {
                "ks_statistic": ks.statistic_value,
                "ks_p_value": ks.p_value,
                "ad_statistic": ad.statistic_value,
                "ad_p_value": ad.p_value,
                "chi2_statistic": chi.statistic_value,
                "chi2_p_value": chi.p_value,
                "chi2_df": chi.degrees_of_freedom,
                "chi2_n_bins": chi.n_bins,
                "chi2_low_expected_count": chi.low_expected_count,
                "n_successful": ks.n_successful,
                "n_failed": ks.n_failed,
            }
        except (ValueError, TypeError, RuntimeError) as exc:
            failed_gof.append(f"{family}: {exc}")
            gof_values = {
                "ks_statistic": None,
                "ks_p_value": None,
                "ad_statistic": None,
                "ad_p_value": None,
                "chi2_statistic": None,
                "chi2_p_value": None,
                "chi2_df": None,
                "chi2_n_bins": None,
                "chi2_low_expected_count": None,
                "n_successful": 0,
                "n_failed": n_bootstrap,
            }
        rows.append(
            {
                "family": family,
                "n_parameters": k,
                "log_likelihood": loglik,
                "aic": aic,
                "delta_aic": None,
                "bic": bic,
                "delta_bic": None,
                **gof_values,
                "shape": fit.shape,
                "longest_period": longest,
                "longest_quantile": float(quantile),
            }
        )

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    best_aic = frame["aic"].min() if frame["aic"].notna().any() else None
    best_bic = frame["bic"].min() if frame["bic"].notna().any() else None
    if best_aic is not None:
        frame["delta_aic"] = frame["aic"] - best_aic
    if best_bic is not None:
        frame["delta_bic"] = frame["bic"] - best_bic

    notes = _build_notes(x.size, estimator, frame, longest)
    if failed_gof:
        notes.append(
            "Bootstrap goodness-of-fit was unavailable for: " + "; ".join(failed_gof)
        )
        notes.append(
            "Those families still appear in the likelihood and quantile comparison."
        )
    settings = {
        "sample_size": x.size,
        "estimator": estimator,
        "n_bootstrap": n_bootstrap,
        "random_state": random_state,
        "n_bins": n_bins,
        "return_periods": periods.tolist(),
        "longest_period": longest,
        "families": available_families(),
        "name": name,
        "units": units,
    }
    return SelectionResult(rows=frame, notes=notes, settings=settings)


def _build_notes(
    n: int, estimator: str, frame: pd.DataFrame, longest: float
) -> list[str]:
    notes = [
        "This report ranks evidence; it does not choose a distribution for you.",
        "Anderson-Darling weights the tails, so prefer its p-value for design quantiles.",
        "A high bootstrap p-value means no evidence against a model, not proof it is true.",
        "Record your choice, estimator, seed and replicates in the analysis project.",
    ]
    if estimator != "mle":
        notes.append(
            "Estimator is not MLE: AIC/BIC are omitted and information criteria "
            "are not comparable."
        )
    else:
        notes.append(
            "AIC/BIC are comparable only because every family was fitted by MLE "
            "on the same sample."
        )
        notes.append(
            "Rule of thumb: delta AIC < 2 means essentially tied; > 10 is strong evidence."
        )
    if n < 30:
        notes.append(
            f"Sample size n={n} is small; small AIC/BIC differences are not meaningful."
        )

    gev = frame.loc[frame["family"] == "gev"].iloc[0]
    xi = float(gev["shape"])
    if abs(xi) < 0.05:
        notes.append(
            f"GEV shape xi={xi:.3f} is near zero: Gumbel is the simpler, "
            "defensible choice unless local rules require GEV."
        )
    else:
        direction = "heavier" if xi > 0 else "bounded"
        notes.append(
            f"GEV shape xi={xi:.3f} gives a {direction} tail; compare quantiles "
            f"at T={longest:.0f} years before deciding."
        )
    gumbel_q = float(frame.loc[frame["family"] == "gumbel", "longest_quantile"].iloc[0])
    gev_q = float(gev["longest_quantile"])
    if gumbel_q > 0 and abs(gev_q - gumbel_q) / gumbel_q > 0.20:
        notes.append(
            f"At T={longest:.0f}, GEV and Gumbel quantiles differ by more than 20%; "
            "the choice materially affects design."
        )
    return notes


def format_selection(result: SelectionResult) -> str:
    """Render a selection report as readable text."""
    settings = result.settings
    lines = [
        "Guided model-selection evidence (no automatic choice)",
        f"Estimator: {settings['estimator']}   sample size: {settings['sample_size']}",
        f"Bootstrap: n={settings['n_bootstrap']}  seed={settings['random_state']}  "
        f"periods={settings['return_periods']}",
        "",
        result.rows.to_string(index=False),
        "",
        "Notes:",
    ]
    lines.extend(f"  - {note}" for note in result.notes)
    return "\n".join(lines)


def _fmt(value: Any, spec: str = ".3f") -> str:
    """Format an optional statistic, using an em dash when it is unavailable."""
    if value is None:
        return "—"
    try:
        if not math.isfinite(float(value)):
            return "—"
    except (TypeError, ValueError):
        return "—"
    return format(float(value), spec)


def format_selection_polished(result: SelectionResult, fingerprint: str) -> str:
    """Return the default, reader-friendly text rendering of ``result``.

    :func:`format_selection` remains the complete technical rendering (the
    CLI's ``--verbose`` mode).  This view keeps every caveat visible and always
    prints the full fingerprint; it never changes the evidence, estimator or
    settings.
    """
    settings = result.settings
    name = settings.get("name") or "dataset"
    units = settings.get("units")
    method = _METHOD_LABELS.get(
        settings["estimator"], str(settings["estimator"])
    )
    periods = ", ".join(f"{period:g}" for period in settings["return_periods"])
    longest = float(settings["longest_period"])

    lines = [
        "HYDRO-FREQ — Model Selection",
        "",
        f"Dataset          {name}",
        f"Observations     {settings['sample_size']}",
    ]
    if units:
        lines.append(f"Units            {units}")
    lines.extend(
        [
            f"Estimator        {method}",
            f"Bootstrap        {settings['n_bootstrap']} replicates, seed "
            f"{settings['random_state']}",
            f"Periods          {periods} years",
            f"Comparison       quantiles at the longest period ({longest:g} years)",
        ]
    )

    lines.extend(
        [
            "",
            f"EVIDENCE (ranked by delta AIC; quantile at T={longest:g} years)",
            f"{'Family':<16} {'dAIC':>7} {'dBIC':>7} {'KS p':>7} "
            f"{'AD p':>7} {'chi2 p':>7} {'Q':>10}",
        ]
    )
    ranked = result.rows.sort_values("delta_aic", na_position="last")
    for row in ranked.itertuples(index=False):
        family = _FAMILY_LABELS.get(row.family, row.family)
        lines.append(
            f"{family:<16} {_fmt(row.delta_aic):>7} {_fmt(row.delta_bic):>7} "
            f"{_fmt(row.ks_p_value):>7} {_fmt(row.ad_p_value):>7} "
            f"{_fmt(row.chi2_p_value):>7} {_fmt(row.longest_quantile, '.2f'):>10}"
        )

    lines.extend(["", "NOTES"])
    lines.extend(f"  - {note}" for note in result.notes)
    lines.extend(["", f"Analysis fingerprint: {fingerprint}"])
    return "\n".join(lines)
