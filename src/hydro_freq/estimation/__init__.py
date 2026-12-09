"""Parameter estimators for the Gumbel, GEV, and later distributions."""

from __future__ import annotations

from typing import Any

from .gumbel import (
    GumbelFit,
    ESTIMATORS,
    fit_gumbel,
    log_likelihood,
    maximum_likelihood,
    method_of_moments,
    probability_weighted_moments,
)
from .gamma import (
    GammaFit,
    GAMMA_ESTIMATORS,
    fit_gamma,
    log_likelihood as gamma_log_likelihood,
)
from .lognormal import (
    LognormalFit,
    LOGNORMAL_ESTIMATORS,
    fit_lognormal,
    log_likelihood as lognormal_log_likelihood,
)
from .lognormal3 import (
    Lognormal3Fit,
    LOGNORMAL3_ESTIMATORS,
    fit_lognormal3,
    log_likelihood as lognormal3_log_likelihood,
)
from .logpearson3 import (
    LogPearson3Fit,
    LOGPEARSON3_ESTIMATORS,
    fit_logpearson3,
    log_likelihood as logpearson3_log_likelihood,
)
from .pearson3 import (
    Pearson3Fit,
    PEARSON3_ESTIMATORS,
    fit_pearson3,
    log_likelihood as pearson3_log_likelihood,
)
from .normal import (
    NormalFit,
    NORMAL_ESTIMATORS,
    fit_normal,
    log_likelihood as normal_log_likelihood,
)
from .gev import (
    GEVFit,
    GEV_ESTIMATORS,
    fit_gev,
    log_likelihood as gev_log_likelihood,
    maximum_likelihood as gev_maximum_likelihood,
    method_of_moments as gev_method_of_moments,
    probability_weighted_moments as gev_probability_weighted_moments,
)

Fit = (
    GumbelFit | GEVFit | NormalFit | LognormalFit | GammaFit
    | Pearson3Fit | LogPearson3Fit | Lognormal3Fit
)

FIT_ESTIMATORS: dict[tuple[str, str], Any] = {
    **{("gumbel", name): func for name, func in ESTIMATORS.items()},
    **{("gev", name): func for name, func in GEV_ESTIMATORS.items()},
    **{("normal", name): func for name, func in NORMAL_ESTIMATORS.items()},
    **{("lognormal", name): func for name, func in LOGNORMAL_ESTIMATORS.items()},
    **{("gamma", name): func for name, func in GAMMA_ESTIMATORS.items()},
    **{("pearson3", name): func for name, func in PEARSON3_ESTIMATORS.items()},
    **{("logpearson3", name): func for name, func in LOGPEARSON3_ESTIMATORS.items()},
    **{("lognormal3", name): func for name, func in LOGNORMAL3_ESTIMATORS.items()},
}

FITTERS: dict[str, Any] = {
    "gumbel": fit_gumbel,
    "gev": fit_gev,
    "normal": fit_normal,
    "lognormal": fit_lognormal,
    "gamma": fit_gamma,
    "pearson3": fit_pearson3,
    "logpearson3": fit_logpearson3,
    "lognormal3": fit_lognormal3,
}


def fit_distribution(values: Any, family: str, method: str) -> Any:
    """Fit a named distribution family with a named estimator."""
    try:
        fitter = FITTERS[family]
    except KeyError as exc:
        raise ValueError(f"Unknown distribution family {family!r}.") from exc
    return fitter(values, method)


def _gumbel_log_likelihood(values: Any, fit: Any) -> float:
    return log_likelihood(values, fit.loc, fit.scale)


def _gev_log_likelihood(values: Any, fit: Any) -> float:
    return gev_log_likelihood(values, fit.loc, fit.scale, fit.shape)


def _normal_log_likelihood(values: Any, fit: Any) -> float:
    return normal_log_likelihood(values, fit.loc, fit.scale)


def _lognormal_log_likelihood(values: Any, fit: Any) -> float:
    return lognormal_log_likelihood(values, fit.loc, fit.scale, fit.shape)


def _gamma_log_likelihood(values: Any, fit: Any) -> float:
    return gamma_log_likelihood(values, fit.loc, fit.scale, fit.shape)


def _pearson3_log_likelihood(values: Any, fit: Any) -> float:
    return pearson3_log_likelihood(values, fit.loc, fit.scale, fit.shape)


def _logpearson3_log_likelihood(values: Any, fit: Any) -> float:
    return logpearson3_log_likelihood(values, fit.loc, fit.scale, fit.shape)


def _lognormal3_log_likelihood(values: Any, fit: Any) -> float:
    return lognormal3_log_likelihood(values, fit.loc, fit.scale, fit.shape)


LOG_LIKELIHOODS: dict[str, Any] = {
    "gumbel": _gumbel_log_likelihood,
    "gev": _gev_log_likelihood,
    "normal": _normal_log_likelihood,
    "lognormal": _lognormal_log_likelihood,
    "gamma": _gamma_log_likelihood,
    "pearson3": _pearson3_log_likelihood,
    "logpearson3": _logpearson3_log_likelihood,
    "lognormal3": _lognormal3_log_likelihood,
}


def estimator_for_fit(fit: Any):
    """Return the estimator matching the fit's distribution family and method."""
    try:
        return FIT_ESTIMATORS[(fit.family, fit.method)]
    except KeyError as exc:
        raise ValueError(
            f"No estimator registered for {fit.family}/{fit.method}."
        ) from exc


def log_likelihood_for_fit(values: Any, fit: Any) -> float:
    """Evaluate the likelihood at ``fit`` using its distribution family."""
    try:
        return LOG_LIKELIHOODS[fit.family](values, fit)
    except KeyError as exc:
        raise ValueError(
            f"No likelihood function registered for {fit.family!r}."
        ) from exc


__all__ = [
    "Fit",
    "FIT_ESTIMATORS",
    "LOG_LIKELIHOODS",
    "estimator_for_fit",
    "log_likelihood_for_fit",
    "FITTERS",
    "fit_distribution",
    "GumbelFit",
    "ESTIMATORS",
    "fit_gumbel",
    "log_likelihood",
    "maximum_likelihood",
    "method_of_moments",
    "probability_weighted_moments",
    "GEVFit",
    "GEV_ESTIMATORS",
    "fit_gev",
    "gev_log_likelihood",
    "gev_maximum_likelihood",
    "gev_method_of_moments",
    "gev_probability_weighted_moments",
    "NormalFit",
    "NORMAL_ESTIMATORS",
    "fit_normal",
    "normal_log_likelihood",
    "LognormalFit",
    "LOGNORMAL_ESTIMATORS",
    "fit_lognormal",
    "lognormal_log_likelihood",
    "GammaFit",
    "GAMMA_ESTIMATORS",
    "fit_gamma",
    "gamma_log_likelihood",
    "Pearson3Fit",
    "PEARSON3_ESTIMATORS",
    "fit_pearson3",
    "pearson3_log_likelihood",
    "LogPearson3Fit",
    "LOGPEARSON3_ESTIMATORS",
    "fit_logpearson3",
    "logpearson3_log_likelihood",
    "Lognormal3Fit",
    "LOGNORMAL3_ESTIMATORS",
    "fit_lognormal3",
    "lognormal3_log_likelihood",
]
