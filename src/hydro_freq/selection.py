"""Guided model-selection evidence for frequency analysis.

This module never chooses a distribution for the user.  It gathers comparable
evidence — information criteria, goodness-of-fit statistics and tail behaviour —
and records explicit caveats so the choice can be defended.  Bootstrap p-values
are opt-in: they require thousands of refits, so the default report is fast and
says plainly that p-values were not calibrated.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from hydro_freq._bootstrap import validate_bootstrap_settings
from hydro_freq.analysis import DEFAULT_RETURN_PERIODS, validate_return_periods
from hydro_freq.data import validate_ams
from hydro_freq.diagnostics import (
    anderson_darling_statistic,
    chi_square_bins,
    chi_square_statistic,
    goodness_of_fit,
    kolmogorov_smirnov_statistic,
)
from hydro_freq.distributions import available_families, ppf
from hydro_freq.estimation import (
    ESTIMATORS,
    fit_distribution,
    log_likelihood_for_fit,
)
from hydro_freq.report import _FAMILY_LABELS, _METHOD_LABELS, _to_jsonable
from hydro_freq.style import Report as TextReport, Style, clamp_width, pack_chunks

COLUMNS = (
    "family", "n_parameters", "log_likelihood", "aic", "delta_aic",
    "bic", "delta_bic", "ks_statistic", "ks_p_value", "ad_statistic",
    "ad_p_value", "chi2_statistic", "chi2_p_value", "chi2_df",
    "chi2_n_bins", "chi2_low_expected_count", "shape", "longest_period",
    "longest_quantile", "n_successful", "n_failed", "n_skipped",
)

_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "FLEXIBLAS_NUM_THREADS",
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


def _validate_workers(workers: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be an integer.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")


def _raw_gof(x: np.ndarray, fit: Any, n_bins: int | None) -> dict[str, Any]:
    """Statistics without p-values: no bootstrap, no simulation, no refits."""
    calculation_errors = (
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    )
    result: dict[str, Any] = {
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
        "n_failed": 0,
        "n_skipped": 0,
    }
    issues: list[str] = []
    try:
        ks = float(kolmogorov_smirnov_statistic(x, fit))
        if not np.isfinite(ks):
            raise ValueError("KS statistic is not finite.")
        result["ks_statistic"] = ks
    except calculation_errors as exc:
        issues.append(f"KS: {exc}")
    try:
        ad = float(anderson_darling_statistic(x, fit))
        if not np.isfinite(ad):
            raise ValueError("Anderson-Darling statistic is not finite.")
        result["ad_statistic"] = ad
    except calculation_errors as exc:
        issues.append(f"Anderson-Darling: {exc}")
    try:
        bins = chi_square_bins(x, fit, n_bins=n_bins)
        chi2 = float(chi_square_statistic(x, fit, n_bins=n_bins))
        if not np.isfinite(chi2):
            raise ValueError("chi-square statistic is not finite.")
        result["chi2_statistic"] = chi2
        result["chi2_df"] = bins.degrees_of_freedom
        result["chi2_n_bins"] = bins.n_bins
        result["chi2_low_expected_count"] = bins.low_expected_count
    except calculation_errors as exc:
        issues.append(f"chi-square: {exc}")
    result["issues"] = issues
    return result


def _failed_evidence(task: tuple[Any, ...], message: str) -> dict[str, Any]:
    """Return an honest all-missing evidence row for a failed family fit."""
    x, family, estimator, longest, n_bootstrap, random_state, n_bins = task
    row: dict[str, Any] = {"family": family}
    for column in COLUMNS:
        if column != "family":
            row[column] = None
    row["error"] = message
    return row


def _family_evidence(task: tuple[Any, ...]) -> dict[str, Any]:
    """Compute one family's evidence; usable both serially and in workers."""
    x, family, estimator, longest, n_bootstrap, random_state, n_bins = task
    calculation_errors = (
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    )
    try:
        fit = fit_distribution(x, family, estimator)
    except calculation_errors as exc:
        return _failed_evidence(task, str(exc))

    issues: list[str] = []
    try:
        loglik = float(log_likelihood_for_fit(x, fit))
        if not np.isfinite(loglik):
            raise ValueError("log-likelihood is not finite.")
    except calculation_errors as exc:
        loglik = None
        issues.append(f"log-likelihood: {exc}")
    fitted_loglik = getattr(fit, "log_likelihood", None)
    maximised = (
        estimator == "mle" and loglik is not None and fitted_loglik is not None
    )
    k = fit.n_parameters

    try:
        quantile_value = float(
            ppf(
                1.0 - 1.0 / longest,
                fit.loc,
                fit.scale,
                fit.shape,
                family=family,
            )
        )
        if not np.isfinite(quantile_value):
            raise ValueError("longest-period quantile is not finite.")
    except calculation_errors as exc:
        quantile_value = None
        issues.append(f"longest-period quantile: {exc}")

    if n_bootstrap is None:
        gof_values = _raw_gof(x, fit, n_bins)
        issues.extend(gof_values.pop("issues", []))
    else:
        try:
            gof = goodness_of_fit(
                x,
                fit,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                n_bins=n_bins,
            )
            ks = gof.get("ks")
            ad = gof.get("anderson_darling")
            chi = gof.get("chi2")
            primary = ks if ks is not None else (ad if ad is not None else chi)
            if primary is None:
                raise RuntimeError(
                    "bootstrap goodness-of-fit returned no statistics."
                )
            if chi is None:
                issues.append(
                    "chi-square: bootstrap statistic unavailable for this sample"
                )
            gof_values = {
                "ks_statistic": (
                    ks.statistic_value if ks is not None else None
                ),
                "ks_p_value": ks.p_value if ks is not None else None,
                "ad_statistic": (
                    ad.statistic_value if ad is not None else None
                ),
                "ad_p_value": ad.p_value if ad is not None else None,
                "chi2_statistic": (
                    chi.statistic_value if chi is not None else None
                ),
                "chi2_p_value": chi.p_value if chi is not None else None,
                "chi2_df": (
                    chi.degrees_of_freedom if chi is not None else None
                ),
                "chi2_n_bins": chi.n_bins if chi is not None else None,
                "chi2_low_expected_count": (
                    chi.low_expected_count if chi is not None else None
                ),
                "n_successful": primary.n_successful,
                "n_failed": primary.n_failed,
                "n_skipped": primary.n_skipped,
            }
        except calculation_errors as exc:
            # Keep whatever raw statistics can still be evaluated; p-values
            # remain explicitly missing rather than being invented.
            raw = _raw_gof(x, fit, n_bins)
            raw_issues = raw.pop("issues", [])
            gof_values = {
                "ks_statistic": raw["ks_statistic"],
                "ks_p_value": None,
                "ad_statistic": raw["ad_statistic"],
                "ad_p_value": None,
                "chi2_statistic": raw["chi2_statistic"],
                "chi2_p_value": None,
                "chi2_df": raw["chi2_df"],
                "chi2_n_bins": raw["chi2_n_bins"],
                "chi2_low_expected_count": raw["chi2_low_expected_count"],
                "n_successful": 0,
                "n_failed": 0,
                "n_skipped": n_bootstrap,
            }
            issues.append(f"bootstrap goodness-of-fit unavailable: {exc}")
            issues.extend(raw_issues)

    row = {
        "family": family,
        "n_parameters": k,
        "log_likelihood": loglik,
        "aic": 2 * k - 2 * loglik if maximised else None,
        "delta_aic": None,
        "bic": k * np.log(x.size) - 2 * loglik if maximised else None,
        "delta_bic": None,
        **gof_values,
        "shape": fit.shape,
        "longest_period": longest,
        "longest_quantile": quantile_value,
    }
    if issues:
        row["error"] = "; ".join(dict.fromkeys(issues))
    return row


def _gather_evidence(
    tasks: list[tuple[Any, ...]], workers: int
) -> list[dict[str, Any]]:
    """Run per-family work serially, or across explicit CPU workers."""
    if workers == 1:
        return [_family_evidence(task) for task in tasks]

    # Fork avoids re-importing NumPy/SciPy in every worker. Thread limits are
    # set before the workers start so each one uses a single BLAS thread.
    previous = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = "1"
        try:
            context = mp.get_context("fork")
        except ValueError:  # platforms without fork
            context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            return list(pool.map(_family_evidence, tasks))
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def model_selection_report(
    values: Sequence[Any],
    *,
    estimator: str = "mle",
    n_bootstrap: int | None = None,
    random_state: int = 0,
    return_periods: Sequence[Any] | None = None,
    n_bins: int | None = None,
    name: str | None = None,
    units: str | None = None,
    workers: int = 1,
) -> SelectionResult:
    """Collect model-selection evidence without making the decision.

    Information criteria are filled only for MLE, so all families are compared
    with the same estimator and sample.  ``n_bootstrap=None`` (the default)
    reports raw KS/AD/chi-square statistics with p-values explicitly omitted;
    an integer ``n_bootstrap`` (>= 100) adds parametric-bootstrap p-values with
    an explicit seed.  ``workers`` only changes the speed of that bootstrap
    path, never the numbers.  ``name`` and ``units`` label the report and are
    recorded in ``settings``; they never affect calculations.
    """
    x = validate_ams(values, label="values")
    if estimator not in ESTIMATORS:
        raise ValueError(
            f"Unknown estimator {estimator!r}; choose from {sorted(ESTIMATORS)}."
        )
    if n_bootstrap is not None:
        validate_bootstrap_settings(n_bootstrap, random_state)
    _validate_workers(workers)
    periods = np.sort(validate_return_periods(return_periods))
    longest = float(periods[-1])

    tasks = [
        (x, family, estimator, longest, n_bootstrap, random_state, n_bins)
        for family in available_families()
    ]
    rows = _gather_evidence(tasks, workers)

    failed_gof = [f"{row['family']}: {row['error']}" for row in rows if row.get("error")]
    for row in rows:
        row.pop("error", None)

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    best_aic = frame["aic"].min() if frame["aic"].notna().any() else None
    best_bic = frame["bic"].min() if frame["bic"].notna().any() else None
    if best_aic is not None:
        frame["delta_aic"] = frame["aic"] - best_aic
    if best_bic is not None:
        frame["delta_bic"] = frame["bic"] - best_bic

    notes = _build_notes(x.size, estimator, frame, longest, n_bootstrap)
    if failed_gof:
        notes.append(
            "Fitting or bootstrap goodness-of-fit was unavailable for: "
            + "; ".join(failed_gof)
        )
        notes.append(
            "Those families remain in the table with missing values; no statistic "
            "was invented for them."
        )
    settings = {
        "sample_size": x.size,
        "estimator": estimator,
        "n_bootstrap": n_bootstrap,
        "p_values_calibrated": n_bootstrap is not None,
        "workers": workers,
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
    n: int,
    estimator: str,
    frame: pd.DataFrame,
    longest: float,
    n_bootstrap: int | None,
) -> list[str]:
    notes = [
        "This report ranks evidence; it does not choose a distribution for you.",
        "Anderson-Darling weights the tails, so prefer its p-value for design quantiles.",
        "Record your choice, estimator, seed and replicates in the analysis project.",
    ]
    if n_bootstrap is None:
        notes.append(
            "GOF p-values are NOT calibrated in the fast default mode; "
            "pass -n 100 (or more) to compute bootstrap p-values."
        )
    else:
        notes.append(
            "A high bootstrap p-value means no evidence against a model, not proof it is true."
        )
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

    def _finite(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    gev_rows = frame.loc[frame["family"] == "gev"]
    gev = gev_rows.iloc[0] if not gev_rows.empty else None
    xi = _finite(gev["shape"]) if gev is not None else None
    if xi is not None:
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
    gumbel_rows = frame.loc[frame["family"] == "gumbel"]
    gumbel_q = (
        _finite(gumbel_rows.iloc[0]["longest_quantile"])
        if not gumbel_rows.empty
        else None
    )
    gev_q = _finite(gev["longest_quantile"]) if gev is not None else None
    if (
        gumbel_q is not None
        and gev_q is not None
        and gumbel_q > 0.0
        and abs(gev_q - gumbel_q) / gumbel_q > 0.20
    ):
        notes.append(
            f"At T={longest:.0f}, GEV and Gumbel quantiles differ by more than 20%; "
            "the choice materially affects design."
        )
    return notes


def _bootstrap_label(settings: dict[str, Any]) -> str:
    if settings.get("n_bootstrap") is None:
        return "off (p-values not calibrated)"
    return (
        f"n={settings['n_bootstrap']}  seed={settings['random_state']}  "
        f"workers={settings['workers']}"
    )


def format_selection(result: SelectionResult) -> str:
    """Render the complete technical selection report as text."""
    settings = result.settings
    lines = [
        "Guided model-selection evidence (no automatic choice)",
        f"Estimator: {settings['estimator']}   sample size: {settings['sample_size']}",
        f"Bootstrap: {_bootstrap_label(settings)}  "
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


def _selection_rows(result: SelectionResult) -> list[list[tuple[str, str]]]:
    """Evidence rows, ranked by delta AIC, as (plain, styled) cell pairs."""
    rows: list[list[tuple[str, str]]] = []
    ranked = result.rows.sort_values("delta_aic", na_position="last")
    for row in ranked.itertuples(index=False):
        family = _FAMILY_LABELS.get(row.family, row.family)
        values = (
            _fmt(row.delta_aic),
            _fmt(row.delta_bic),
            _fmt(row.ks_statistic),
            _fmt(row.ks_p_value),
            _fmt(row.ad_statistic),
            _fmt(row.ad_p_value),
            _fmt(row.chi2_statistic),
            _fmt(row.chi2_p_value),
            _fmt(row.longest_quantile, ".2f"),
        )
        rows.append([(family, family)] + [(value, value) for value in values])
    return rows


def format_selection_polished(
    result: SelectionResult,
    fingerprint: str,
    *,
    style: Style | None = None,
    width: int = 80,
    bars: bool = True,
) -> str:
    """Return the default, reader-friendly text rendering of ``result``.

    :func:`format_selection` remains the complete technical rendering (the
    CLI's ``--verbose`` mode).  This view keeps every caveat visible and always
    prints the full fingerprint; it never changes the evidence, estimator or
    settings.  When bootstrap p-values are off, the table shows ``—`` in every
    p column and says so in the header.  The evidence table keeps its natural
    width even when that exceeds the prose layout width.
    """
    s = style if style is not None else Style.plain()
    r = TextReport(s, clamp_width(width))
    settings = result.settings
    name = settings.get("name") or "dataset"
    units = settings.get("units")
    method = _METHOD_LABELS.get(settings["estimator"], str(settings["estimator"]))
    periods = ", ".join(f"{period:g}" for period in settings["return_periods"])
    longest = float(settings["longest_period"])

    title = (
        f"{s.title('HYDRO-FREQ')} {s.muted(s.dash())} "
        f"{s.strong('Model Selection')}"
    )
    subtitle = (
        f"{s.accent(method)} {s.muted(s.bullet())} "
        f"{s.muted(str(settings['sample_size']) + ' observations')}"
    )
    r.header(title, s.muted(name), subtitle)

    r.section("Dataset")
    r.kv("Dataset", name)
    r.kv("Observations", s.strong(str(settings["sample_size"])))
    if units:
        r.kv("Units", units)
    r.kv("Estimator", method)
    r.kv("Bootstrap", _bootstrap_label(settings))
    r.kv("Periods", f"{periods} years")
    r.kv(
        "Comparison",
        f"quantiles at the longest period ({longest:g} years)",
    )

    r.section(
        f"EVIDENCE (ranked by delta AIC; quantile at T={longest:g} years)",
        upper=False,
    )
    r.table(
        [
            "Family", "dAIC", "dBIC", "KS", "KS p",
            "AD", "AD p", "chi2", "chi2 p", "Q",
        ],
        _selection_rows(result),
        ["left"] + ["right"] * 9,
    )

    if result.notes:
        r.section("Notes")
        for note in result.notes:
            r.note(note)

    r.section("Learn more")
    chunks = [
        s.muted("hydro-freq explain") + " " + s.accent(term)
        for term in ("select", "aic", "bic", "xi", "p-value")
    ]
    r.lines.extend("  " + line for line in pack_chunks(chunks, r.width))

    r.blank()
    r.lines.append("  " + s.muted(f"fingerprint  {fingerprint}"))
    return r.render()
