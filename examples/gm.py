import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hydro-Freq v1 — Gumbel (EV1) example

    This notebook imports the package functions; it does not duplicate the production formulas. `loc`/`scale` follow `scipy.stats.gumbel_r` (HYFRAN may call them `u`/`alpha`). Bootstrap settings are explicit and reproducible.
    """)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    from hydro_freq.estimation.gumbel import method_of_moments, maximum_likelihood, probability_weighted_moments
    from hydro_freq.analysis import return_period_table

    ams = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
    fit = method_of_moments(ams)
    print('loc =', fit.loc, ' scale =', fit.scale, ' method =', fit.method)
    return_period_table(fit, [2, 5, 10, 20, 50, 100])
    return (
        ams,
        fit,
        maximum_likelihood,
        method_of_moments,
        pd,
        probability_weighted_moments,
        return_period_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compare estimators

    The estimators are separate functions; MoM uses `ddof=1`, MLE reports convergence, and PWM follows the L-moment formula in `SPEC.md`.
    """)


@app.cell
def _(
    ams,
    maximum_likelihood,
    method_of_moments,
    pd,
    probability_weighted_moments,
):
    fits = {
        'mom': method_of_moments(ams),
        'mle': maximum_likelihood(ams),
        'pwm': probability_weighted_moments(ams),
    }
    pd.DataFrame({
        'loc': {k: f.loc for k, f in fits.items()},
        'scale': {k: f.scale for k, f in fits.items()},
        'converged': {k: f.converged for k, f in fits.items()},
    })


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Empirical plotting positions

    These are empirical non-exceedance probabilities, not fitted probabilities.
    """)


@app.cell
def _(ams):
    from hydro_freq.plotting_positions import plotting_positions

    plotting_positions(ams, method='gringorten')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Diagnostics and uncertainty

    Parameters were fitted from the same sample, so KS/AD p-values use bootstrap refitting rather than naive one-sample p-values. Intervals are bootstrap percentile intervals and are not claimed to match HYFRAN.
    """)


@app.cell
def _(ams, fit, pd):
    from hydro_freq.diagnostics import goodness_of_fit
    from hydro_freq.uncertainty import bootstrap_quantile_intervals

    settings = dict(n_bootstrap=1000, random_state=0)
    gof = goodness_of_fit(ams, fit, **settings)
    pd.DataFrame({
        'statistic': {k: v.statistic_value for k, v in gof.items()},
        'bootstrap_p': {k: v.p_value for k, v in gof.items()},
    })
    intervals = bootstrap_quantile_intervals(fit, [2, 10, 100], confidence_level=0.95, **settings)
    pd.DataFrame({
        'return_period_years': intervals.return_periods,
        'quantile': intervals.point_estimates,
        'lower': intervals.lower,
        'upper': intervals.upper,
    })


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## GEV (v2)

    GEV adds a shape parameter `xi`; at `xi = 0` it is exactly Gumbel. SciPy's `genextreme` shape is `c = -xi`. The example below uses the same AMS and the same analysis functions.
    """)


@app.cell
def _(ams, return_period_table):
    from hydro_freq.estimation.gev import maximum_likelihood as gev_mle
    from hydro_freq.compare import compare_hyfran_reference, format_comparison

    gev_fit = gev_mle(ams)
    print('loc=%.3f scale=%.3f xi=%.4f' % (gev_fit.loc, gev_fit.scale, gev_fit.shape))
    return_period_table(gev_fit, [2, 10, 100, 1000])
    return compare_hyfran_reference, format_comparison


@app.cell
def _(compare_hyfran_reference, format_comparison):
    import json
    from pathlib import Path

    reference = json.loads(Path('hyfran_reference.json').read_text(encoding='utf-8'))
    comparison = compare_hyfran_reference(reference)
    print(format_comparison(comparison))


if __name__ == "__main__":
    app.run()
