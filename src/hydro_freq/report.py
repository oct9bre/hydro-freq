"""Assemble analysis results into a report and JSON-safe output.

This module contains no statistical formulas: it formats values produced by
the estimation, analysis, diagnostics, and uncertainty modules.  Likelihood
reporting distinguishes maximised MLE likelihood from a likelihood merely
evaluated at a MoM/PWM estimate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import numpy as np
import pandas as pd

from hydro_freq.analysis import return_period_table
from hydro_freq.data import AMSData
from hydro_freq.diagnostics import GOFResult
from hydro_freq.estimation import Fit, log_likelihood_for_fit
from hydro_freq.plotting_positions import plotting_positions
from hydro_freq.style import (
    Report as TextReport,
    Style,
    bar,
    clamp_width,
    pack_chunks,
    range_bar,
)
from hydro_freq.uncertainty import BootstrapCIResult


def k_parameters(fit: Fit) -> int:
    """Number of fitted parameters, as declared by the fit itself."""
    return fit.n_parameters


HYFRAN_CAVEAT = (
    "Bootstrap results are parametric-bootstrap percentile results from the "
    "fitted model; they are not claimed to be HYFRAN intervals."
)
GEV_CONVENTION_NOTE = (
    "GEV shape is reported as xi; scipy.stats.genextreme uses c = -xi, and "
    "xi = 0 reduces to Gumbel."
)


@dataclass(frozen=True)
class AnalysisReport:
    """presentation-ready collection of results, settings, and warnings."""

    dataset: dict[str, Any]
    fit: dict[str, Any]
    information_criteria: dict[str, Any]
    return_periods: pd.DataFrame
    plotting_positions: pd.DataFrame | None
    diagnostics: dict[str, GOFResult] | None
    quantile_intervals: BootstrapCIResult | None
    distribution_comparison: pd.DataFrame | None
    warnings: list[str]
    comparison_failures: dict[str, str] = field(default_factory=dict)
    comparison_statistic_failures: dict[str, dict[str, str]] = field(
        default_factory=dict
    )


def build_report(
    data: AMSData,
    fit: Fit,
    *,
    return_periods: Any = None,
    plotting_position_method: str | None = None,
    diagnostics_results: dict[str, GOFResult] | None = None,
    quantile_intervals: BootstrapCIResult | None = None,
    distribution_comparison: pd.DataFrame | None = None,
) -> AnalysisReport:
    """Combine a fit with optional tables, diagnostics, and intervals."""
    warnings: list[str] = []
    k = k_parameters(fit)

    if fit.method == "mle":
        loglik = fit.log_likelihood
        information = {
            "log_likelihood": loglik,
            "aic": 2 * k - 2 * loglik,
            "bic": k * np.log(fit.sample_size) - 2 * loglik,
            "k": k,
            "note": "Log-likelihood is maximised because parameters were fitted by MLE.",
        }
        fit_details = {
            "distribution": fit.family,
            "shape": fit.shape,
            "method": fit.method,
            "loc": fit.loc,
            "scale": fit.scale,
            "sample_size": fit.sample_size,
            "converged": fit.converged,
            "optimiser_message": fit.optimiser_message,
            "log_likelihood": loglik,
            "log_likelihood_at_estimate": None,
        }
    else:
        at_estimate = log_likelihood_for_fit(data.values, fit)
        information = {
            "log_likelihood": None,
            "aic": None,
            "bic": None,
            "k": None,
            "note": (
                "Parameters were not fitted by maximum likelihood, so AIC/BIC "
                "are not reported. The likelihood below is evaluated at the "
                "estimate, not maximised."
            ),
        }
        fit_details = {
            "distribution": fit.family,
            "shape": fit.shape,
            "method": fit.method,
            "loc": fit.loc,
            "scale": fit.scale,
            "sample_size": fit.sample_size,
            "converged": None,
            "optimiser_message": None,
            "log_likelihood": None,
            "log_likelihood_at_estimate": at_estimate,
        }
        warnings.append(
            f"{fit.method.upper()} parameters do not maximise the likelihood; "
            "AIC/BIC are omitted and log_likelihood_at_estimate is not maximised."
        )

    if fit.family == "gev":
        warnings.append(GEV_CONVENTION_NOTE)

    if data.excluded_count:
        warnings.append(
            f"{data.excluded_count} imported row(s) were excluded by the explicit "
            "inclusion column; no exclusions were inferred."
        )
    if diagnostics_results or quantile_intervals:
        warnings.append(HYFRAN_CAVEAT)

    comparison_failures: dict[str, str] = {}
    comparison_statistic_failures: dict[str, dict[str, str]] = {}
    if distribution_comparison is not None:
        raw_failures = distribution_comparison.attrs.get("failures", {})
        if isinstance(raw_failures, dict):
            comparison_failures = {
                str(family): str(message)
                for family, message in raw_failures.items()
            }
        raw_stat_failures = distribution_comparison.attrs.get(
            "statistic_failures", {}
        )
        if isinstance(raw_stat_failures, dict):
            comparison_statistic_failures = {
                str(family): {
                    str(statistic): str(message)
                    for statistic, message in details.items()
                }
                for family, details in raw_stat_failures.items()
                if isinstance(details, dict)
            }
        for family, message in comparison_failures.items():
            warnings.append(
                f"Distribution comparison fit failed for {family}: {message}"
            )
        for family, details in comparison_statistic_failures.items():
            for statistic, message in details.items():
                warnings.append(
                    f"Distribution comparison could not compute {statistic} "
                    f"for {family}: {message}"
                )

    return AnalysisReport(
        dataset={
            "name": data.name,
            "units": data.units,
            "period": data.period,
            "source": data.source,
            "imported_count": data.imported_count,
            "active_count": data.active_count,
            "excluded_count": data.excluded_count,
            "value_column": data.value_column,
            "inclusion_column": data.inclusion_column,
        },
        fit=fit_details,
        information_criteria=information,
        return_periods=return_period_table(fit, return_periods),
        plotting_positions=(
            plotting_positions(data.values, plotting_position_method)
            if plotting_position_method is not None
            else None
        ),
        diagnostics=diagnostics_results,
        quantile_intervals=quantile_intervals,
        distribution_comparison=distribution_comparison,
        warnings=warnings,
        comparison_failures=comparison_failures,
        comparison_statistic_failures=comparison_statistic_failures,
    )


def _to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy/Pandas/dataclass values to JSON-safe values."""
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, pd.DataFrame):
        return [_to_jsonable(row) for row in value.to_dict(orient="records")]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    """Return a JSON-safe dictionary representation of ``report``."""
    payload = {
        "dataset": report.dataset,
        "fit": report.fit,
        "information_criteria": report.information_criteria,
        "return_periods": report.return_periods,
        "plotting_positions": report.plotting_positions,
        "diagnostics": report.diagnostics,
        "quantile_intervals": report.quantile_intervals,
        "distribution_comparison": report.distribution_comparison,
        "distribution_comparison_failures": report.comparison_failures,
        "distribution_comparison_statistic_failures": (
            report.comparison_statistic_failures
        ),
        "warnings": report.warnings,
    }
    return _to_jsonable(payload)


def format_report_text(report: AnalysisReport) -> str:
    """Return a human-readable text rendering of ``report``."""
    lines: list[str] = []
    dataset = report.dataset
    lines.append(
        f"Dataset: {dataset['name']} "
        f"(active={dataset['active_count']}, imported={dataset['imported_count']}, "
        f"excluded={dataset['excluded_count']})"
    )
    if dataset["units"]:
        lines.append(f"Units: {dataset['units']}")
    if dataset["period"]:
        lines.append(f"Period: {dataset['period']}")
    if dataset["source"]:
        lines.append(f"Source: {dataset['source']}")

    fit = report.fit
    lines.append(f"Distribution: {fit['distribution']}")
    lines.append(f"Estimator: {fit['method']}")
    lines.append(
        f"loc: {fit['loc']:.10g}   scale: {fit['scale']:.10g}   "
        f"shape: {fit['shape']:.10g}"
    )
    lines.append(f"sample size: {fit['sample_size']}")
    if fit["log_likelihood"] is not None:
        lines.append(f"maximised log-likelihood: {fit['log_likelihood']:.10g}")
    if fit["log_likelihood_at_estimate"] is not None:
        lines.append(
            "log_likelihood_at_estimate (not maximised): "
            f"{fit['log_likelihood_at_estimate']:.10g}"
        )
    info = report.information_criteria
    if info["aic"] is not None:
        lines.append(f"AIC: {info['aic']:.10g}   BIC: {info['bic']:.10g}")

    lines.append("")
    lines.append("Return periods:")
    lines.append(report.return_periods.to_string(index=False))

    if report.plotting_positions is not None:
        lines.append("")
        lines.append("Empirical plotting positions:")
        lines.append(report.plotting_positions.to_string(index=False))

    if report.diagnostics:
        lines.append("")
        lines.append("Goodness of fit (bootstrap-calibrated):")
        for name, result in report.diagnostics.items():
            extra = ""
            if result.n_bins is not None:
                extra = f", bins={result.n_bins}, df={result.degrees_of_freedom}"
                if result.low_expected_count:
                    extra += ", expected<5"
            lines.append(
                f"  {name}: statistic={result.statistic_value:.6g}, "
                f"p={result.p_value:.6g} "
                f"(bootstrap n={result.n_bootstrap}, successful={result.n_successful}, "
                f"failed={result.n_failed}, skipped={result.n_skipped}, "
                f"seed={result.random_state}, "
                f"refit={result.estimator}{extra})"
            )

    if report.quantile_intervals is not None:
        interval = report.quantile_intervals
        lines.append("")
        lines.append(
            f"Quantile intervals ({interval.method_label}, "
            f"{interval.confidence_level:.0%}, refit={interval.estimator}, "
            f"bootstrap n={interval.n_bootstrap}, successful={interval.n_successful}, "
            f"failed={interval.n_failed}, skipped={interval.n_skipped}, "
            f"seed={interval.random_state}):"
        )
        table = pd.DataFrame(
            {
                "return_period_years": interval.return_periods,
                "quantile": interval.point_estimates,
                "lower": interval.lower,
                "upper": interval.upper,
            }
        )
        lines.append(table.to_string(index=False))

    if report.distribution_comparison is not None:
        lines.append("")
        lines.append(
            "Distribution comparison (AIC/BIC only when the estimator is MLE):"
        )
        lines.append(report.distribution_comparison.to_string(index=False))
        if report.comparison_failures:
            lines.append("Comparison fit failures:")
            for family, message in report.comparison_failures.items():
                lines.append(f"  {family}: {message}")
        if report.comparison_statistic_failures:
            lines.append("Comparison statistic failures:")
            for family, details in report.comparison_statistic_failures.items():
                for statistic, message in details.items():
                    lines.append(f"  {family} {statistic}: {message}")

    if report.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in report.warnings)
    return "\n".join(lines)


_METHOD_LABELS = {
    "mle": "Maximum Likelihood",
    "mom": "Method of Moments",
    "pwm": "Probability-Weighted Moments (L-moments)",
}
_FAMILY_LABELS = {
    "gumbel": "Gumbel (EV1)",
    "gev": "GEV",
    "normal": "Normal",
    "lognormal": "Log-Normal",
    "lognormal3": "Log-Normal 3P",
    "gamma": "Gamma",
    "pearson3": "Pearson III",
    "logpearson3": "Log-Pearson III",
}
_STATISTIC_LABELS = {
    "ks": "KS",
    "anderson_darling": "Anderson-Darling",
    "chi2": "Chi-square",
}
_SHAPE_LABELS = {
    "gev": "Shape (xi)",
    "lognormal": "Shape (sigma)",
    "lognormal3": "Shape (sigma)",
    "gamma": "Shape (a)",
    "pearson3": "Shape (skewness)",
    "logpearson3": "Shape (skewness)",
}
_NO_SHAPE_FAMILIES = {"gumbel", "normal"}


def _explain_terms(report: AnalysisReport) -> list[str]:
    """Terms that explain the caveats and conventions in this report."""
    terms = ["return-period", "loc", "scale"]
    if report.fit["distribution"] == "gev":
        terms.append("xi")
    if report.diagnostics:
        terms.append("p-value")
        if "chi2" in report.diagnostics:
            terms.append("chi-square")
        terms.append("bootstrap")
    if report.quantile_intervals is not None:
        terms.extend(["intervals", "bootstrap"])
    if any("likelihood" in warning for warning in report.warnings):
        terms.append("aic")
    return list(dict.fromkeys(terms))


def format_report_polished(
    report: AnalysisReport,
    fingerprint: str,
    *,
    style: Style | None = None,
    width: int = 80,
    bars: bool = True,
) -> str:
    """Return the default, reader-friendly text rendering of ``report``.

    The complete technical rendering remains available through
    :func:`format_report_text` (the CLI's ``--verbose`` mode).  This view keeps
    every caveat visible and always prints the full fingerprint; it never
    changes a fitted value, estimator, or setting.  Styling is optional and
    defaults to plain, so callers outside the CLI need no terminal.
    """
    s = style if style is not None else Style.plain()
    r = TextReport(s, clamp_width(width))
    dataset, fit = report.dataset, report.fit
    family = _FAMILY_LABELS.get(fit["distribution"], fit["distribution"])
    method = _METHOD_LABELS.get(fit["method"], fit["method"])
    name = dataset.get("name") or "dataset"
    units = dataset.get("units")

    title = (
        f"{s.title('HYDRO-FREQ')} {s.muted(s.dash())} "
        f"{s.strong('Frequency Analysis')}"
    )
    subtitle = (
        f"{s.accent(family)} {s.muted(s.bullet())} {method} "
        f"{s.muted(s.bullet())} "
        f"{s.muted(str(dataset['active_count']) + ' observations')}"
    )
    r.header(title, s.muted(name), subtitle)

    r.section("Dataset")
    counts = (
        f"{s.strong(str(dataset['active_count']))} active"
        f"  {s.muted(s.bullet())}  {dataset['imported_count']} imported"
        f"  {s.muted(s.bullet())}  {dataset['excluded_count']} excluded"
    )
    r.kv("Observations", counts)
    if units:
        r.kv("Units", units)
    if dataset.get("period"):
        r.kv("Period", dataset["period"])
    if dataset.get("source"):
        r.kv("Source", dataset["source"])

    r.section("Parameters")
    r.kv("Location", s.strong(f"{fit['loc']:.4f}"))
    r.kv("Scale", s.strong(f"{fit['scale']:.4f}"))
    shape = fit.get("shape")
    if fit["distribution"] not in _NO_SHAPE_FAMILIES and shape is not None:
        label = _SHAPE_LABELS.get(fit["distribution"], "Shape")
        r.kv(label, s.strong(f"{shape:.6g}"))
    if fit["log_likelihood"] is not None:
        r.kv("Log-likelihood", f"{fit['log_likelihood']:.4f}")
    elif fit["log_likelihood_at_estimate"] is not None:
        r.kv("Log-lik (at est.)", f"{fit['log_likelihood_at_estimate']:.4f}")
    info = report.information_criteria
    if info.get("aic") is not None:
        r.kv(
            "Fit criteria",
            f"AIC {info['aic']:.2f}   BIC {info['bic']:.2f}",
        )

    r.section("Return periods")
    rows = list(report.return_periods.itertuples(index=False))
    peak = max((row.quantile for row in rows), default=0.0)
    table_rows = []
    for row in rows:
        pct = (1.0 - row.non_exceedance_probability) * 100.0
        label = f"{row.return_period_years:g} yr"
        cells = [
            (label, label),
            (f"{pct:.1f}%", s.muted(f"{pct:.1f}%")),
            (f"{row.quantile:.2f}", s.strong(f"{row.quantile:.2f}")),
        ]
        if bars:
            cells.append(("size", bar(row.quantile, peak, 12, s)))
        table_rows.append(cells)
    headers = ["Period", "Exceedance", f"Quantile{' (' + units + ')' if units else ''}"]
    aligns = ["left", "right", "right"]
    if bars:
        headers.append("Size")
        aligns.append("left")
    r.table(headers, table_rows, aligns)

    if report.diagnostics:
        r.section("Goodness of fit")
        rows = []
        for key, result in report.diagnostics.items():
            label = _STATISTIC_LABELS.get(key, key)
            p_value = result.p_value
            p_text = f"{p_value:.4f}"
            rows.append([
                (label, label),
                (f"{result.statistic_value:.4f}", f"{result.statistic_value:.4f}"),
                (p_text, s.warn(p_text) if p_value < 0.05 else s.strong(p_text)),
            ])
        r.table(["Test", "Statistic", "p"], rows, ["left", "right", "right"])
        items = list(report.diagnostics.items())
        signatures = {
            (
                result.n_bootstrap,
                result.n_successful,
                result.n_failed,
                result.n_skipped,
                result.random_state,
            )
            for _, result in items
        }
        r.blank()
        if len(signatures) == 1:
            first = items[0][1]
            r.lines.append(
                "  " + s.muted(
                    f"bootstrap n={first.n_bootstrap}, "
                    f"successful={first.n_successful}, failed={first.n_failed}, "
                    f"skipped={first.n_skipped}, seed={first.random_state}"
                )
            )
        else:
            for key, result in items:
                label = _STATISTIC_LABELS.get(key, key)
                r.lines.append(
                    "  " + s.muted(
                        f"{label}: n={result.n_bootstrap}, "
                        f"successful={result.n_successful}, "
                        f"failed={result.n_failed}, "
                        f"skipped={result.n_skipped}, "
                        f"seed={result.random_state}"
                    )
                )

    if report.quantile_intervals is not None:
        interval = report.quantile_intervals
        r.section(
            f"Uncertainty ({interval.confidence_level:.0%} bootstrap percentile)"
        )
        show_range = r.width >= 68
        axis_lo = min(interval.lower)
        axis_hi = max(interval.upper)
        dash = "–" if s.unicode else "-"
        rows = []
        for period, estimate, lower, upper in zip(
            interval.return_periods,
            interval.point_estimates,
            interval.lower,
            interval.upper,
        ):
            label = f"{period:g} yr"
            span = f"{lower:.2f} {dash} {upper:.2f}"
            cells = [
                (label, label),
                (f"{estimate:.2f}", s.strong(f"{estimate:.2f}")),
                (span, span),
            ]
            if show_range:
                cells.append(
                    ("range", range_bar(axis_lo, axis_hi, lower, estimate, upper, s))
                )
            rows.append(cells)
        headers = ["Period", "Estimate", "Interval"] + (["Range"] if show_range else [])
        aligns = ["left", "right", "right"] + (["left"] if show_range else [])
        r.table(headers, rows, aligns)
        r.blank()
        r.lines.append(
            "  " + s.muted(
                f"percentile intervals, refit={interval.estimator}, "
                f"n={interval.n_bootstrap}, "
                f"successful={interval.n_successful}, "
                f"failed={interval.n_failed}, skipped={interval.n_skipped}, "
                f"seed={interval.random_state}"
            )
        )

    if report.plotting_positions is not None:
        r.section("Plotting positions")
        r.lines.append("  " + s.muted("full empirical table: run with --verbose"))

    if report.distribution_comparison is not None:
        r.section("Model comparison")
        r.lines.append(
            "  " + s.muted(
                f"{len(report.distribution_comparison)} families compared with "
                f"{fit['method']}; full table: --verbose"
            )
        )
        if report.comparison_failures:
            names = ", ".join(report.comparison_failures)
            r.lines.append("  " + s.warn(f"fit failures: {names}"))
        if report.comparison_statistic_failures:
            names = ", ".join(report.comparison_statistic_failures)
            r.lines.append("  " + s.warn(f"statistic failures: {names}"))

    if report.warnings:
        r.section("Notes")
        for warning in report.warnings:
            r.note(warning)

    r.section("Learn more")
    chunks = [
        s.muted("hydro-freq explain") + " " + s.accent(term)
        for term in _explain_terms(report)
    ]
    r.lines.extend("  " + line for line in pack_chunks(chunks, r.width))

    r.blank()
    r.lines.append("  " + s.muted(f"fingerprint  {fingerprint}"))
    return r.render()
