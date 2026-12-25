# Hydro-Freq concepts — a beginner's guide

You do not need to read every file to understand this project. This guide explains
what the code is *for*, what each piece does, and how the pieces connect. The
exact rules and conventions are in `spec.md`; this is the friendly version.
For a step-by-step interactive version, start with the
[notebook tutorial](../notebooks/README.md) — `00_quickstart.ipynb` assumes no
background at all.

## 1. The big picture

Hydro-Freq answers one question:

> Given a list of yearly maximum rainfalls (or flows), how big is the event we
> should expect once every `T` years?

It answers it by fitting a probability curve to the observations, then reading
the answer off that curve.

```text
CSV or array
   → validate the numbers          (data.py)
   → fit a distribution            (estimation/)
   → compute return-period values  (analysis.py)
   → optional: check the fit       (diagnostics.py)
   → optional: quantify uncertainty(uncertainty.py)
   → assemble text or JSON         (report.py, cli.py)
```

Everything else exists to make that pipeline safe and understandable: explicit
settings, no silently dropped rows, tests, and reproducible random numbers.

## 2. Words you will keep seeing

| Word | Plain meaning |
|---|---|
| **AMS** | Annual Maximum Series: one value per year, the largest event of that year. |
| **`loc`** | Where the distribution sits on the x-axis. HYFRAN may call it `u`. |
| **`scale`** | How spread out the distribution is. HYFRAN may call it `alpha`. |
| **`shape` (`xi`)** | Tail heaviness, GEV only. `xi = 0` means Gumbel. |
| **CDF** | Curve giving "probability of being at or below this value". |
| **quantile / PPF** | The inverse: "value corresponding to this probability". |
| **`q`** | Non-exceedance probability: chance the value is *not* exceeded. |
| **`T`** | Return period in years: the event is exceeded on average once per `T` years. |
| **`X_T`** | The estimated value for return period `T`. |
| **estimator** | A recipe for guessing `loc`/`scale`/`shape` from the data. |
| **bootstrap** | Repeatedly simulating fake histories from the fitted curve to measure uncertainty. |
| **empirical** | Computed directly from the ranked observations, not from the fitted curve. |
| **fitted** | Computed from the fitted distribution. |

The key relationship is:

```
q = 1 - 1/T          e.g. T = 100  →  q = 0.99
X_T = loc + scale × y(T)
```

where `y(T)` is the "reduced variate", a number depending only on `T` (and on
`xi` for GEV).

## 3. Follow one command through the code

Take this command:

```bash
hydro-freq data.csv --value-column flow --estimator mom \
    --return-periods 2 10 100 --json
```

The calls, in order:

1. `cli.main()` parses the arguments.
2. `data.load_ams_csv()` reads the CSV and selects the `flow` column.
3. `data.validate_ams()` checks it is 1-D, numeric, finite, and has ≥ 3 values.
4. `estimation.gumbel.fit_gumbel(..., "mom")` dispatches to
   `method_of_moments()`, which returns a `GumbelFit` with `loc` and `scale`.
5. `analysis.return_period_table(fit, [2, 10, 100])` builds the table.
6. `report.build_report()` packages dataset info, parameters and the table.
7. `report.report_to_dict()` converts NumPy/Pandas objects to plain JSON types,
   and `json.dumps()` writes them to stdout — nothing else goes to stdout.

Add `--diagnostics` and the pipeline also calls `diagnostics.goodness_of_fit()`.
Add `--intervals` and it calls `uncertainty.bootstrap_quantile_intervals()`.
Both use `_bootstrap.bootstrap_refits()` internally: simulate, refit with the
same estimator, repeat.

The CLI is Unix-style: stdout is data, stderr is diagnostics, exit codes are
0/1/2, `-` means stdin, and short flags such as `-c`, `-d`, `-e`, `-T`, `-n`,
`-s`, `-j` work alongside the long names. Subcommands (`analyze`, `compare`,
`hyfran`, `project`, `plot`, `select`, `explain`) are available; the original
single-command form is an alias for `analyze`. `hydro-freq explain <term>` is
the instant, plain-language answer to a vocabulary question; this guide is the
long answer. Colour is off unless on a TTY, and never in JSON.

## 4. Module map

| File | Its one job |
|---|---|
| `data.py` | Validate an AMS; load CSV with explicit column/inclusion choices. |
| `distributions/base.py` | Shared validators and the Gumbel core formulas. |
| `distributions/gumbel.py` | Public Gumbel `cdf`, `sf`, `ppf`, `isf` (re-exported from base). |
| `distributions/gev.py` | The same four functions for GEV; `xi = 0` uses the Gumbel core. |
| `distributions/normal.py` | Pure Normal functions. |
| `distributions/lognormal.py` | Pure Log-Normal functions (`loc = 0`, log-space parameters). |
| `distributions/gamma.py` | Pure Gamma functions (`loc = 0`, shape and scale). |
| `distributions/pearson3.py` | Pure Pearson III functions (shape = skewness). |
| `distributions/logpearson3.py` | Pure base-10 Log-Pearson III functions. |
| `distributions/lognormal3.py` | Pure three-parameter Log-Normal functions. |
| `estimation/gumbel.py` | Gumbel MoM, MLE, PWM and the `GumbelFit` result. |
| `estimation/gev.py` | The three GEV estimators and the `GEVFit` result. |
| `estimation/normal.py` | Normal MoM/MLE/PWM and `NormalFit`. |
| `estimation/lognormal.py` | Log-Normal MoM/MLE/PWM in log-space. |
| `estimation/gamma.py` | Gamma MoM/MLE/PWM and `GammaFit`. |
| `estimation/pearson3.py` | Pearson III MoM/MLE/PWM and `Pearson3Fit`. |
| `estimation/logpearson3.py` | Base-10 Log-Pearson III estimators in log space. |
| `estimation/lognormal3.py` | Three-parameter Log-Normal MoM/MLE/PWM. |
| `comparison.py` | Fit every family the same way and show likelihood, AIC/BIC and KS/AD/chi-square side by side. |
| `selection.py` | Guided model-selection evidence with caveats; never auto-selects a distribution. |
| `plots.py` | Turn fits/tables into Matplotlib axes; no formulas, no `show()`. |
| `project.py` | Year-aware datasets, stored analysis settings, JSON save/load and fingerprints. |
| `analysis.py` | Return-period tables and fitted probabilities for observed values. |
| `plotting_positions.py` | Empirical probabilities from ranks (Weibull, Hazen, Cunnane, Gringorten). |
| `diagnostics.py` | KS, AD and chi-square statistics plus bootstrap-calibrated p-values. |
| `uncertainty.py` | Bootstrap percentile confidence intervals for quantiles. |
| `_bootstrap.py` | Shared simulation/refit machinery and failure accounting. |
| `report.py` | Format results as text or JSON-safe dictionaries. |
| `cli.py` | Argument parsing and exit codes. |
| `explanations.py` | Short plain-language term answers for `hydro-freq explain`; pure stdlib. |
| `decisions.py` | Canonical table of conventions, verified HYFRAN matches and documented differences. |
| `canonical.py` | Shared verified numbers; regenerates the marked facts blocks in four docs. |
| `compare.py` | Compare results with a recorded reference, e.g. your HYFRAN table. |

Only `report.py` and `cli.py` deal with presentation. Only `distributions/`
contains pure formulas. No module computes the same formula twice.

## 5. The maths, gently

### The curve and its inverse

A distribution is just a curve mapping a value to a probability:

- `cdf(x)` → "what fraction of years stay below `x`?"
- `ppf(q)` → "what value is exceeded with this probability?"

They are inverses: `cdf(ppf(q)) ≈ q`. For a 100-year event, `q = 0.99`, so the
design value is `ppf(0.99)`.

### Three ways to fit the curve

| Estimator | Idea |
|---|---|
| **MoM** | Match the sample mean and standard deviation. Gumbel MoM must use `ddof=1`. |
| **MLE** | Pick the parameters that make the observed data most likely; checks optimiser convergence. |
| **PWM / L-moments** | Match weighted averages of the sorted data; often more stable for skewed samples. |

They can give different answers. The code never switches between them silently —
you always choose one, and the report states which one was used.

### GEV in one sentence

GEV adds a shape parameter `xi`: `xi = 0` is Gumbel; `xi > 0` gives a heavier
tail, so long-return-period estimates become larger. **SciPy's `genextreme`
uses `c = -xi`** — this sign conversion is handled and tested.

### KS, Anderson–Darling, chi-square, and why we simulate

KS, AD and chi-square measure how far the data sit from the fitted curve. But the curve was
fitted to those very data, so the usual textbook p-values are too optimistic.
Hydro-Freq therefore:

1. pretends the fitted curve is the truth and generates a fake history of the
   same length,
2. refits the curve to that fake history with the same estimator,
3. recomputes the statistic,
4. repeats many times and counts how often the fake statistic is at least as
   extreme as the real one.

That count gives the p-value. Random seed and replicate count are always
explicit, so results are reproducible. All three statistics share one set of
refits, so adding chi-square does not change the KS/AD numbers or triple the
work. Replicate accounting is explicit: `n_failed` counts attempted refits or
statistics that failed, `n_skipped` counts replicates not attempted after an
early stop made the 90% success threshold unreachable, and
`n_successful + n_failed + n_skipped == n_bootstrap`.

Chi-square compares counts in bins rather than sorted values. Hydro-Freq uses
**equal-probability bins**: the inner edges are fitted quantiles `F⁻¹(j/k)`, so
each bin has expected count `n/k` under the fitted model. The default is ten
bins, reduced only for short samples; `--n-bins` sets it explicitly and invalid
requests are rejected. Its degrees of freedom are `k − 1 − n_parameters`, but
the reported p-value is the bootstrap one, not the textbook chi-square table
value. Short samples set `low_expected_count=True` because `n/k < 5`.
The three statistics are evaluated independently: when chi-square bins cannot
be formed on a short sample, calibrated KS and Anderson-Darling results are
still reported and the chi-square fields remain missing.

### Confidence intervals the same way

For a return-period quantile, the same simulation gives a cloud of possible
answers. The 5th and 95th percentiles of that cloud form a 90% **percentile
interval**. These are bootstrap intervals, not HYFRAN intervals unless its
method is verified.

## 6. A worked example

```python
import numpy as np
from hydro_freq.estimation.gumbel import method_of_moments
from hydro_freq.analysis import return_period_table

ams = np.array([120.0, 145.0, 132.0, 167.0, 151.0, 138.0, 190.0, 161.0])
fit = method_of_moments(ams)
print(fit.loc, fit.scale)
print(return_period_table(fit, [2, 10, 100]).to_string(index=False))
```

Output (verified; numbers rounded for readability):

```text
140.5784 17.1887
   return_period_years  non_exceedance_probability  reduced_variate   quantile
                   2.0                        0.50         0.366513 146.878287
                  10.0                        0.90         2.250367 179.259359
                 100.0                        0.99         4.600149 219.649134
```

Read it like this: a "10-year" rainfall is estimated at about 179 mm for this
sample. `q = 0.9` means a 10% chance of exceedance in any one year.

GEV on the same data, with the optional checks:

```python
from hydro_freq.estimation.gev import maximum_likelihood
from hydro_freq.diagnostics import goodness_of_fit
from hydro_freq.uncertainty import bootstrap_quantile_intervals

gev_fit = maximum_likelihood(ams)
print(gev_fit.loc, gev_fit.scale, gev_fit.shape)

gof = goodness_of_fit(ams, fit, n_bootstrap=100, random_state=0)
for name, result in gof.items():
    print(name, result.statistic_value, result.p_value,
          result.n_successful, result.n_failed, result.n_skipped)

ci = bootstrap_quantile_intervals(fit, [10, 100],
                                  confidence_level=0.9,
                                  n_bootstrap=100, random_state=0)
print(ci.lower, ci.upper)
```

Verified output:

```text
141.8021 18.1451 -0.1207
ks 0.1123 1.000 100 0 0
anderson_darling 0.1244 1.000 100 0 0
[156.34 177.67] [202.74 265.19]
```

A p-value of `1.000` here means that, in 100 simulated histories from the
fitted curve, none produced a statistic larger than the observed one. It is
not proof of a perfect fit; with only 100 replicates the smallest possible
p-value is about `0.01`.

## 7. More than one distribution

Eight families are available: Gumbel, GEV, Normal, Log-Normal, Log-Normal 3P,
Gamma, Pearson III and Log-Pearson III. Every fit carries a `family`, `loc`,
`scale`, an optional `shape`, and an explicit `n_parameters` count (2 for
Normal/Log-Normal/Gamma, 3 for GEV, Pearson III, Log-Pearson III and Log-Normal
3P). Quantiles, reduced variates, simulation and fitted probabilities dispatch
on `family`, so `analysis.py` and the bootstrap never assume a location-scale
formula.

Log-Normal 2P and Gamma fix `loc = 0`. Log-Normal 3P estimates a free threshold
and requires values above it. Pearson III shape is the population skewness
(`tau3 = gamma / 6`), and Log-Pearson III fits Pearson III to `log10(x)`.
All three estimators (MLE, MoM, L-moments) exist for every family. To see the
families side by side, use `--compare` or `comparison.compare_distributions()`;
it never chooses a distribution for you, and AIC/BIC appear only for MLE.

## 8. Choosing a distribution

`hydro-freq select ...` does not decide for you. It fits every family with the
same estimator and shows ΔAIC/ΔBIC, raw KS/AD/chi-square statistics, the GEV
shape and long-return quantiles. By default p-values are explicitly off (`—`)
so the report is fast; `-n 100` (or more) opts into bootstrap calibration and
`-w N` only changes how many CPU workers perform that slow step. It then lists
caveats: ΔAIC < 2 means essentially
tied, AD emphasises the tails, a high p-value is not proof, information criteria
are only comparable under MLE on the same sample, and small samples cannot
discriminate well. Hydrological practice and the return periods you design for
matter at least as much as the ranking.

## 9. Reproducible projects

`project.py` adds a layer above the statistics: a `HydrologicalDataset` keeps
years, values and metadata; an `AnalysisConfig` records every setting that
changes the result; a `Project` bundles both with a schema and engine version.
`run_project()` calls the same engine functions you already know, and
`save_project()` / `load_project()` store and restore the whole thing as JSON.

A `fingerprint` (SHA-256 of the canonical data + settings + engine version)
tells you whether two analyses really used identical inputs. The CLI exposes
this with `--year-column`, `--save-project` and `--project`; using `--project`
with other analysis options is an error, so settings cannot be silently changed.

## 10. Common confusions

- **`u`/`alpha` vs `loc`/`scale`** — same quantities, different names. We use
  `loc`/`scale` everywhere.
- **Empirical vs fitted probabilities** — `plotting_positions.py` uses ranks
  only; `analysis.py` uses the fitted curve. They are not interchangeable.
  Tied observations share their average rank and plotting position.
- **`xi` vs SciPy `c`** — our `xi` is SciPy's `c` with the sign flipped.
- **Why not just use `scipy.stats.kstest`?** — because the parameters were
  fitted from the same sample, so its p-value is not calibrated.
- **Why is the default T list just a convenience?** — HYFRAN's default list may
  differ, and we do not claim otherwise.
- **Why are there two packages under `estimation/`?** — v1 was Gumbel-only;
  v2 added GEV. They share constants and validators via `constants.py` and
  `distributions/base.py`, but the estimators stay separate and explicit.

## 11. Where to look when changing something

| If you change... | Run... |
|---|---|
| input rules or CSV loading | `tests/test_data.py` |
| distribution functions | `tests/test_distributions_*.py` (one file per family) |
| estimators | `tests/test_estimation_*.py` (one file per family) |
| family dispatch / fit contract | `tests/test_engine_generalization.py` |
| distribution comparison | `tests/test_comparison.py` |
| model-selection guidance | `tests/test_selection.py` |
| plots | `tests/test_plots.py` |
| projects/reproducibility | `tests/test_project.py` |
| return periods | `tests/test_analysis.py`, `tests/test_gev_integration.py` |
| plotting positions | `tests/test_plotting_positions.py` |
| KS/AD/chi-square and bootstrap p-values | `tests/test_diagnostics.py`, `tests/test_diagnostics_chisquare.py` |
| confidence intervals | `tests/test_uncertainty.py` |
| report/CLI | `tests/test_report.py`, `tests/test_cli.py`, `tests/test_cli_unix.py` |
| HYFRAN comparison | `tests/test_compare_hyfran.py`, `tests/test_hyfran_screenshots.py` |
| shared layering | `tests/test_layering.py` |

<!-- BEGIN GENERATED FACTS -->
The full suite is `python3 -m pytest` (721 tests at the
time of writing, including the twelve tutorial notebooks). Verified
reference values: GEV MLE: loc=43.8002, scale=14.5090, xi=0.255857; T=10/50/100 = 87.95/140.98/171.08 mm; chi-square 3.3188 (df=6, HYFRAN printed 3.32); Gumbel at T=100: MoM 133.19 mm, MLE 122.17 mm.
<!-- END GENERATED FACTS -->

For the exact record of what was verified against the HYFRAN screenshots, what
is a deliberate difference and what is merely a convention, see `decisions.md`
(or `hydro-freq explain decisions`). It is generated from `decisions.py` and is
the single source of truth for those claims.

## 12. What is deliberately absent

GUI/TUI, GIS, database or web features, HYFRAN
project-file import, and automatic distribution selection. Plots are available
as files/axes via `plots.py`, but there is no interactive graphical application. GEV shape is bounded to `(-0.9, 2.0)` for numerical
stability. Bootstrap intervals are percentile intervals, not verified HYFRAN
intervals.

For precise rules, see `spec.md`; for verification protocols, see `testing.md`.
