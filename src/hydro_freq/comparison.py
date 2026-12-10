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
from hydro_freq.estimation import fit_distribution, log_likelihood_for_fit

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
    rows: list[dict[str, Any]] = []

    for family in distributions.available_families():
        fit = fit_distribution(x, family, estimator)
        loglik = log_likelihood_for_fit(x, fit)
        maximised = estimator == "mle" and fit.log_likelihood is not None
        k = fit.n_parameters
        bins = chi_square_bins(x, fit)
        rows.append(
            {
                "family": family,
                "method": estimator,
                "n_parameters": k,
                "loc": fit.loc,
                "scale": fit.scale,
                "shape": fit.shape,
                "log_likelihood": loglik,
                "likelihood_label": "maximised" if maximised else "at_estimate",
                "aic": 2 * k - 2 * loglik if maximised else None,
                "bic": k * np.log(x.size) - 2 * loglik if maximised else None,
                "ks_statistic": kolmogorov_smirnov_statistic(x, fit),
                "ad_statistic": anderson_darling_statistic(x, fit),
                "chi2_statistic": chi_square_statistic(x, fit),
                "chi2_n_bins": bins.n_bins,
                "chi2_df": bins.degrees_of_freedom,
            }
        )

    return pd.DataFrame(rows, columns=list(COLUMNS)).sort_values("family").reset_index(
        drop=True
    )
