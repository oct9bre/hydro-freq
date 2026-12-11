"""Checks against values read directly from the HYFRAN result screenshots.

The user-supplied HYFRAN result screenshots were the primary evidence; they
were consulted during development but are **not redistributed** with this
project. Convenience JSON/CSV files accompanying them are *not* references:
their values were hardcoded approximations, not extracted from the screenshots
(the Gumbel table was labelled "approximate").

HYFRAN labels the GEV parameters ``u`` (loc), ``alpha`` (scale) and ``k``;
``k`` is SciPy's ``c``, so our ``xi = -k``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2_distribution
from scipy.stats import skew

from hydro_freq import compare
from hydro_freq.diagnostics import chi_square_bins, chi_square_statistic
from hydro_freq.distributions import ppf
from hydro_freq.estimation import fit_distribution
from hydro_freq.estimation.gev import _gamma, _population_skewness

REFERENCE = json.loads(compare.DEFAULT_REFERENCE.read_text(encoding="utf-8"))
X = np.array(REFERENCE["ams"])
PERIODS = np.array([1.4286, 2, 3, 5, 10, 20, 50, 100, 200, 1000, 2000, 10000])
Q = 1.0 - 1.0 / PERIODS

# Values transcribed from the HYFRAN "Resultats" screenshots (not redistributed).
SCREENSHOTS = {
    ("gumbel", "mom"): {
        "u": 45.3914, "alpha": 19.0869, "k": 0.0,
        "xt": [41.8, 52.4, 62.6, 74.0, 88.3, 102, 120, 133, 146, 177, 190, 221],
    },
    ("gumbel", "mle"): {
        "u": 45.8308, "alpha": 16.7675, "k": 0.0,
        "xt": [42.7, 52.0, 61.0, 71.0, 83.6, 95.6, 111, 123, 135, 162, 173, 200],
    },
    ("gumbel", "pwm"): {
        "u": 45.562, "alpha": 18.7914, "k": 0.0,
        "xt": [42.1, 52.4, 62.5, 73.7, 87.8, 101, 119, 132, 145, 175, 188, 219],
    },
    ("gev", "mom"): {
        "u": 45.2831, "alpha": 18.3873, "k": -0.0274489,
        "xt": [41.9, 52.1, 62.1, 73.4, 88, 102, 121, 135, 150, 185, 201, 238],
    },
    ("gev", "mle"): {
        "u": 43.8002, "alpha": 14.509, "k": -0.255857,
        "xt": [41.2, 49.4, 58.5, 70.3, 87.9, 108, 141, 171, 207, 319, 384, 586],
    },
    ("gev", "pwm"): {
        "u": 44.2239, "alpha": 15.561, "k": -0.173988,
        "xt": [41.4, 50.1, 59.4, 70.9, 87.1, 105, 131, 154, 180, 252, 290, 399],
    },
}


def _quantiles(family: str, method: str) -> np.ndarray:
    fit = fit_distribution(X, family, method)
    return np.asarray(
        ppf(Q, fit.loc, fit.scale, fit.shape, family=family), dtype=float
    )


@pytest.mark.parametrize(
    "family,method,tolerance",
    [
        ("gumbel", "mom", 0.001),
        ("gumbel", "pwm", 0.001),
        ("gev", "mle", 0.001),
        ("gev", "pwm", 0.02),
    ],
)
def test_parameters_match_hyfran_screenshots(
    family: str, method: str, tolerance: float
) -> None:
    fit = fit_distribution(X, family, method)
    reference = SCREENSHOTS[(family, method)]
    assert fit.loc == pytest.approx(reference["u"], abs=tolerance)
    assert fit.scale == pytest.approx(reference["alpha"], abs=tolerance)
    assert fit.shape == pytest.approx(-reference["k"], abs=tolerance)


@pytest.mark.parametrize("method", ["mom", "pwm"])
def test_gumbel_quantiles_match_hyfran_screenshots(method: str) -> None:
    # Screenshot quantiles are printed to 0.1 mm below 100 and 1 mm above.
    np.testing.assert_allclose(
        _quantiles("gumbel", method),
        SCREENSHOTS[("gumbel", method)]["xt"],
        atol=0.6,
        rtol=0.0,
    )


def test_gev_mle_quantiles_match_hyfran_screenshots() -> None:
    np.testing.assert_allclose(
        _quantiles("gev", "mle"), SCREENSHOTS[("gev", "mle")]["xt"], atol=0.5, rtol=0.0
    )


def test_gev_mle_chi_square_matches_hyfran_adequation_tab() -> None:
    fit = fit_distribution(X, "gev", "mle")
    statistic = chi_square_statistic(X, fit)
    bins = chi_square_bins(X, fit)
    # HYFRAN: X2 = 3.32, p = 0.7679, ddl = 6, nombre de classes = 10.
    assert statistic == pytest.approx(3.32, abs=0.005)
    assert bins.n_bins == 10
    assert bins.degrees_of_freedom == 6
    assert chi2_distribution.sf(statistic, bins.degrees_of_freedom) == pytest.approx(
        0.7679, abs=0.0005
    )


def test_our_gumbel_mle_is_at_least_as_good_as_hyfrans() -> None:
    fit = fit_distribution(X, "gumbel", "mle")
    reference = SCREENSHOTS[("gumbel", "mle")]
    from hydro_freq.estimation.gumbel import log_likelihood

    ours = log_likelihood(X, fit.loc, fit.scale)
    theirs = log_likelihood(X, reference["u"], reference["alpha"])
    # HYFRAN's printed Gumbel MLE is slightly sub-optimal; ours solves the
    # score equations exactly and must not have lower likelihood.
    assert ours >= theirs - 1e-9
    assert abs(fit.loc - reference["u"]) < 0.2
    assert abs(fit.scale - reference["alpha"]) < 0.3


def test_gev_mom_difference_is_explained_by_moment_convention() -> None:
    # Our GEV MoM uses population variance (ddof=0) and biased skewness.
    # HYFRAN uses ddof=1 variance and the bias-corrected skewness; reproducing
    # that convention matches the screenshot to its printed precision.
    ours = fit_distribution(X, "gev", "mom")
    reference = SCREENSHOTS[("gev", "mom")]
    assert abs(ours.shape - (-reference["k"])) > 0.003

    observed_skew = float(skew(X, bias=False))
    xi = float(brentq(lambda s: _population_skewness(s) - observed_skew, -0.9, 0.32))
    g1 = _gamma(1.0 - xi)
    variance = float(X.var(ddof=1))
    scale = float(np.sqrt(variance * xi**2 / (_gamma(1.0 - 2.0 * xi) - g1**2)))
    loc = float(X.mean() - scale * (g1 - 1.0) / xi)
    assert loc == pytest.approx(reference["u"], abs=0.001)
    assert scale == pytest.approx(reference["alpha"], abs=0.001)
    assert xi == pytest.approx(-reference["k"], abs=0.0001)
