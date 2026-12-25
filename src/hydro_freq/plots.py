"""Plotting helpers that consume existing fits and tables.

This module contains no statistical formulas: it only turns results from
``analysis``, ``comparison``, ``plotting_positions`` and ``uncertainty`` into
Matplotlib axes.  Functions accept an optional ``ax`` so they can be embedded
in a notebook or a future GUI, and they never call ``plt.show()``.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from hydro_freq import distributions
from hydro_freq.analysis import validate_return_periods
from hydro_freq.comparison import compare_distributions
from hydro_freq.plotting_positions import plotting_positions
from hydro_freq.uncertainty import BootstrapCIResult

SUPPORTED_SUFFIXES = {".png", ".svg", ".pdf", ".jpg", ".jpeg"}


def _axes(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def plot_frequency_curve(
    values: Any,
    fit: Any,
    *,
    plotting_position: str = "weibull",
    return_periods: Any = None,
    intervals: BootstrapCIResult | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Empirical plotting positions with the fitted quantile curve.

    If ``intervals`` is supplied, its bootstrap percentile band is shaded.
    """
    ax = _axes(ax)
    empirical = plotting_positions(values, plotting_position)
    ax.scatter(
        empirical["non_exceedance_probability"],
        empirical["observed_value"],
        label="Empirical positions",
        s=28,
        zorder=3,
    )

    if return_periods is None:
        q = np.linspace(0.001, 0.999, 300)
    else:
        periods = np.sort(validate_return_periods(return_periods))
        q = 1.0 - 1.0 / periods
    curve = np.asarray(
        distributions.ppf(q, fit.loc, fit.scale, fit.shape, family=fit.family),
        dtype=float,
    )
    ax.plot(q, curve, label=f"Fitted {fit.family} ({fit.method})")

    if intervals is not None:
        q_intervals = 1.0 - 1.0 / intervals.return_periods
        ax.fill_between(
            q_intervals,
            intervals.lower,
            intervals.upper,
            alpha=0.2,
            label=f"{intervals.confidence_level:.0%} bootstrap band",
        )

    ax.set_xlabel("Non-exceedance probability q")
    ax.set_ylabel("Observed / fitted value")
    ax.set_title(f"Frequency curve — {fit.family} ({fit.method})")
    ax.grid(alpha=0.25)
    ax.legend()
    return ax


def plot_return_period_curve(
    fit: Any,
    return_periods: Any = None,
    *,
    intervals: BootstrapCIResult | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Fitted quantile versus return period on a logarithmic x-axis."""
    from hydro_freq.analysis import return_period_table

    ax = _axes(ax)
    table = return_period_table(fit, return_periods)
    ax.plot(
        table["return_period_years"],
        table["quantile"],
        marker="o",
        label=f"Fitted {fit.family} ({fit.method})",
    )
    if intervals is not None:
        ax.fill_between(
            intervals.return_periods,
            intervals.lower,
            intervals.upper,
            alpha=0.2,
            label=f"{intervals.confidence_level:.0%} bootstrap band",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Return period T (years)")
    ax.set_ylabel("Quantile")
    ax.set_title(f"Return-period curve — {fit.family} ({fit.method})")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    return ax


def plot_distribution_comparison(
    values: Any,
    *,
    estimator: str = "mle",
    return_periods: Any = None,
    ax: Axes | None = None,
) -> Axes:
    """Overlay the fitted return-period curve of every supported family."""
    ax = _axes(ax)
    periods = np.sort(validate_return_periods(return_periods))
    q = 1.0 - 1.0 / periods
    table = compare_distributions(values, estimator=estimator)
    failures = set(table.attrs.get("failures", {}))
    for row in table.itertuples(index=False):
        if row.family in failures:
            continue
        params = (row.loc, row.scale, row.shape)
        if not all(np.isfinite(float(value)) for value in params):
            continue
        if float(row.scale) <= 0.0:
            continue
        try:
            curve = np.asarray(
                distributions.ppf(q, row.loc, row.scale, row.shape, family=row.family),
                dtype=float,
            )
        except (ValueError, TypeError, RuntimeError, ArithmeticError):
            continue
        if not np.all(np.isfinite(curve)):
            continue
        ax.plot(periods, curve, marker="o", label=f"{row.family} ({estimator})")
    ax.set_xscale("log")
    ax.set_xlabel("Return period T (years)")
    ax.set_ylabel("Quantile")
    ax.set_title(f"Distribution comparison ({estimator})")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    return ax


def plot_qq(values: Any, fit: Any, *, ax: Axes | None = None) -> Axes:
    """Q-Q diagnostic: fitted theoretical quantiles versus observed values."""
    ax = _axes(ax)
    empirical = plotting_positions(values, "weibull")
    theoretical = np.asarray(
        distributions.ppf(
            empirical["non_exceedance_probability"].to_numpy(),
            fit.loc,
            fit.scale,
            fit.shape,
            family=fit.family,
        ),
        dtype=float,
    )
    observed = empirical["observed_value"].to_numpy()
    ax.scatter(theoretical, observed, label="Observed")
    limits = [
        float(min(theoretical.min(), observed.min())),
        float(max(theoretical.max(), observed.max())),
    ]
    ax.plot(limits, limits, linestyle="--", label="1:1 line")
    ax.set_xlabel("Fitted theoretical quantile")
    ax.set_ylabel("Observed value")
    ax.set_title(f"Q-Q plot — {fit.family} ({fit.method})")
    ax.grid(alpha=0.25)
    ax.legend()
    return ax


def save_plot(ax: Axes, path: str | Path) -> None:
    """Save an axes to ``path``; ``-`` writes PNG bytes to stdout.

    Writing to stdout is useful for pipelines such as
    ``hydro-freq analyze ... -p - | icat -``.  A file path must still carry one
    of the supported image suffixes.
    """
    if str(path) == "-":
        buffer = io.BytesIO()
        ax.figure.tight_layout()
        ax.figure.savefig(buffer, format="png", bbox_inches="tight")
        plt.close(ax.figure)
        try:
            sys.stdout.buffer.write(buffer.getvalue())
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            # The consumer closed the pipe (e.g. `head`, or `icat` exiting).
            # Redirect stdout so interpreter shutdown cannot re-raise, then
            # finish quietly as a normal Unix tool would.
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        return
    target = Path(path)
    if target.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported plot suffix {target.suffix!r}; "
            f"choose from {sorted(SUPPORTED_SUFFIXES)}."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(target)
    plt.close(ax.figure)
