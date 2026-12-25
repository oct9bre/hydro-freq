"""Compare the supported distributions on the same AMS.

This is an engine-level comparison only: each family is fitted with the same
named estimator and settings, and the resulting likelihood, information
criteria and goodness-of-fit statistics are reported side by side.  It does
not select a distribution for the user, and AIC/BIC are reported only when
the estimator is MLE.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from hydro_freq import distributions
from hydro_freq.data import validate_ams
from hydro_freq.diagnostics import (
    anderson_darling_statistic,
    chi_square_bins,
    chi_square_statistic,
    kolmogorov_smirnov_statistic,
)
from hydro_freq.estimation import ESTIMATORS, fit_distribution, log_likelihood_for_fit

COLUMNS = (
    "family",
    "method",
    "n_parameters",
    "loc",
    "scale",
    "shape",
    "log_likelihood",
    "likelihood_label",
    "aic",
    "bic",
    "ks_statistic",
    "ad_statistic",
    "chi2_statistic",
    "chi2_n_bins",
    "chi2_df",
)


def compare_distributions(
    values: Sequence[Any], *, estimator: str = "mle"
) -> pd.DataFrame:
    """Fit every registered distribution with the same estimator.

    Parameters
    ----------
    values:
        One-dimensional validated AMS.
    estimator:
        Estimator applied to every family.  Information criteria are filled
        only for ``"mle"``; for other estimators they are ``None`` and the
        likelihood is labelled ``at_estimate``.

    Returns
    -------
    pandas.DataFrame
        One row per distribution family, sorted alphabetically by ``family``.
    """
    x = validate_ams(values, label="values")
    if estimator not in ESTIMATORS:
        raise ValueError(
            f"Unknown estimator {estimator!r}; choose from {sorted(ESTIMATORS)}."
        )
    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    statistic_failures: dict[str, dict[str, str]] = {}
    calculation_errors = (
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    )

    def _empty_row(family: str) -> dict[str, Any]:
        return {
            "family": family,
            "method": estimator,
            "n_parameters": None,
            "loc": np.nan,
            "scale": np.nan,
            "shape": np.nan,
            "log_likelihood": np.nan,
            "likelihood_label": "failed",
            "aic": np.nan,
            "bic": np.nan,
            "ks_statistic": np.nan,
            "ad_statistic": np.nan,
            "chi2_statistic": np.nan,
            "chi2_n_bins": np.nan,
            "chi2_df": np.nan,
        }

    for family in distributions.available_families():
        try:
            fit = fit_distribution(x, family, estimator)
        except calculation_errors as exc:
            # Keep the family visible with honest missing values.  No statistic
            # is invented and the other families still get a full comparison.
            failures[family] = str(exc)
            rows.append(_empty_row(family))
            continue

        row = _empty_row(family)
        row.update(
            {
                "method": fit.method,
                "n_parameters": fit.n_parameters,
                "loc": fit.loc,
                "scale": fit.scale,
                "shape": fit.shape,
                "likelihood_label": "at_estimate",
            }
        )
        family_stat_failures: dict[str, str] = {}

        try:
            loglik = float(log_likelihood_for_fit(x, fit))
            if not np.isfinite(loglik):
                raise ValueError("log-likelihood is not finite.")
        except calculation_errors as exc:
            family_stat_failures["log_likelihood"] = str(exc)
            row["log_likelihood"] = np.nan
            row["likelihood_label"] = "failed"
        else:
            fitted_loglik = getattr(fit, "log_likelihood", None)
            maximised = estimator == "mle" and fitted_loglik is not None
            k = fit.n_parameters
            row["log_likelihood"] = loglik
            row["likelihood_label"] = "maximised" if maximised else "at_estimate"
            row["aic"] = 2 * k - 2 * loglik if maximised else None
            row["bic"] = k * np.log(x.size) - 2 * loglik if maximised else None

        try:
            ks = float(kolmogorov_smirnov_statistic(x, fit))
            if not np.isfinite(ks):
                raise ValueError("KS statistic is not finite.")
            row["ks_statistic"] = ks
        except calculation_errors as exc:
            family_stat_failures["ks_statistic"] = str(exc)

        try:
            ad = float(anderson_darling_statistic(x, fit))
            if not np.isfinite(ad):
                raise ValueError("Anderson-Darling statistic is not finite.")
            row["ad_statistic"] = ad
        except calculation_errors as exc:
            family_stat_failures["ad_statistic"] = str(exc)

        try:
            bins = chi_square_bins(x, fit)
            chi2 = float(chi_square_statistic(x, fit))
            if not np.isfinite(chi2):
                raise ValueError("chi-square statistic is not finite.")
            row["chi2_statistic"] = chi2
            row["chi2_n_bins"] = bins.n_bins
            row["chi2_df"] = bins.degrees_of_freedom
        except calculation_errors as exc:
            family_stat_failures["chi2_statistic"] = str(exc)

        if family_stat_failures:
            statistic_failures[family] = family_stat_failures
        rows.append(row)

    table = pd.DataFrame(rows, columns=list(COLUMNS)).sort_values("family").reset_index(
        drop=True
    )
    if failures:
        table.attrs["failures"] = failures
    if statistic_failures:
        table.attrs["statistic_failures"] = statistic_failures
    return table
