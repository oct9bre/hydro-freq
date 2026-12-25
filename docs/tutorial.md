# Hydro-Freq tutorial

A hands-on walkthrough from a raw CSV to a complete, reproducible flood-frequency
analysis. Every command and code snippet below was executed; the outputs shown are
real. For the *why* behind the numbers, read [`concepts.md`](concepts.md) afterwards.

**Prefer interactive lessons?** Use the [notebook tutorial](../notebooks/README.md):
start with `notebooks/00_quickstart.ipynb`, then follow the numbered series through
every distribution, estimator, diagnostic and CLI command. The notebooks have
saved outputs, so they can also be read without running any code.

## 1. Before you start

You need Python 3.10+ with NumPy, SciPy, Pandas and Matplotlib. No virtual
environment is required.

```bash
cd /path/to/Hydro-Freq
python3 -c "import numpy, scipy, pandas, matplotlib; print('libraries OK')"
libraries OK

python3 -m hydro_freq.cli --help | head -3
usage: hydro-freq [-h] [--value-column VALUE_COLUMN] ...
```

Optional: install the package so the short commands work from any directory:

```bash
python3 -m pip install -e . --no-deps
hydro-freq --help
```

When running from the repository without installing, use
`python3 -m hydro_freq.cli ...`; with the package installed, use
`hydro-freq ...`. Both are equivalent.

The CLI is Unix-style: stdout is data, stderr is diagnostics, and exit codes are
0 (success), 1 (data/runtime error) and 2 (usage error). Short flags match long
ones: `-c` value column, `-d` distribution, `-e` estimator, `-T` return periods,
`-n` replicates, `-s` seed, `-j` JSON, `-o` output file, `-q` quiet. Optional
subcommands like `hydro-freq analyze|compare|hyfran|project|plot` are available;
the command form used in this tutorial remains valid as an alias for `analyze`.
Run `hydro-freq --install-completion zsh` (or `bash`, or `fish`) and reload the
shell to enable Tab completion. It covers all commands, `project run|show`,
option values and the `explain` terms. The
[README](../README.md#tab-completion) explains what the installer changes.

## 2. Make a sample dataset

Create `tutorial.csv` with ten annual maximum flows (mm). It deliberately has
**two numeric columns**, so you must say which one is the observations:

```csv
year,flow
2015,12
2016,15
2017,18
2018,22
2019,27
2020,31
2021,38
2022,45
2023,52
2024,60
```

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow --estimator mom \
    --return-periods 2 10 100
```

Rules worth remembering:

- A value column is required unless the file has exactly one numeric column.
- An inclusion column (`--inclusion-column`) must be named explicitly; nothing
  is excluded by inference.
- Blank lines and non-finite values raise an error; they are never dropped.
- At least three observations are required.

## 3. Your first analysis

Run the Gumbel method-of-moments fit and read the output:

```text
  HYDRO-FREQ — Frequency Analysis                                       tutorial
  Gumbel (EV1) · Method of Moments · 10 observations

  DATASET ────────────────────────────────────────────────────────────────────
  Observations     10 active  ·  10 imported  ·  0 excluded
  Units            mm

  PARAMETERS ─────────────────────────────────────────────────────────────────
  Location         24.6507
  Scale            12.7324
  Log-lik (at est.) -41.1364

  RETURN PERIODS ─────────────────────────────────────────────────────────────
  Period   Exceedance   Quantile (mm)   Size
  ──────   ──────────   ─────────────   ────
  2 yr          50.0%           29.32   ████▎
  10 yr         10.0%           53.30   ███████▋
  100 yr         1.0%           83.22   ████████████

  NOTES ──────────────────────────────────────────────────────────────────────
  ! MOM parameters do not maximise the likelihood; AIC/BIC are omitted and
    log_likelihood_at_estimate is not maximised.

  LEARN MORE ─────────────────────────────────────────────────────────────────
  hydro-freq explain return-period   hydro-freq explain loc
  hydro-freq explain scale   hydro-freq explain aic

  fingerprint  aa82a9e9acf9badb7983420d239889f63cbcb4d6883b0187780ed0ba330772f6
```

The default view is deliberately short and readable. Add `-V` / `--verbose` for the full technical report (reduced variate, full precision, likelihood label). `-j` still returns the complete JSON document.

How to read it:

- `loc` and `scale` are the fitted distribution parameters (HYFRAN may call
  them `u` and `alpha`). `shape = 0` means Gumbel.
- `q = 1 − 1/T`: a 10-year event has `q = 0.90`, i.e. a 10% exceedance chance
  in any one year.
- `quantile` is the estimated event size: about **53.3 mm** for T = 10 and
  **83.2 mm** for T = 100.
- The warning is important: MoM did not maximise the likelihood, so AIC/BIC are
  omitted and the reported likelihood is only *evaluated at the estimate*.

Prefer machine-readable output? Add `--json`:

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow --estimator mom \
    --return-periods 2 10 100 --json
```

The stdout is a single valid JSON document (no progress text):

```json
{
  "dataset": {
    "active_count": 10, "imported_count": 10, "excluded_count": 0,
    "name": "tutorial", "value_column": "flow"
  },
  "fit": {
    "converged": null, "distribution": "gumbel", "loc": 24.650661872975374,
    "method": "mom", "scale": 12.732395446195762, "shape": 0.0,
    "sample_size": 10, "log_likelihood": null,
    "log_likelihood_at_estimate": -41.1364262283654
  },
  "information_criteria": {
    "aic": null, "bic": null, "k": null,
    "note": "Parameters were not fitted by maximum likelihood, so AIC/BIC are not reported. ..."
  },
  "return_periods": [
    {"non_exceedance_probability": 0.5, "quantile": 29.317249, "return_period_years": 2.0},
    {"non_exceedance_probability": 0.9, "quantile": 53.303229, "return_period_years": 10.0},
    {"non_exceedance_probability": 0.99, "quantile": 83.221581, "return_period_years": 100.0}
  ],
  "warnings": ["MOM parameters do not maximise the likelihood; ..."]
}
```

## 4. Try the three estimators

Same sample, same return periods, different recipes for guessing the parameters:

| `--estimator` | `loc` | `scale` | `X₁₀₀` | Note |
|---|---:|---:|---:|---|
| `mom` | 24.651 | 12.732 | 83.22 | sample std with `ddof=1` |
| `mle` | 24.637 | 12.453 | 81.92 | converged; AIC 86.26, BIC 86.87 |
| `pwm` | 23.876 | 14.074 | 88.62 | L-moments; often more stable for skew |

Example command:

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow --estimator mle \
    --return-periods 2 10 100
```

MLE reports a maximised log-likelihood of −41.1325 and information criteria;
MoM and PWM report `log_likelihood_at_estimate` instead. Never treat those as
maximised values, and never let the tool pick an estimator for you.

## 5. Try the other distributions

`--distribution` accepts `gumbel`, `gev`, `normal`, `lognormal` and `gamma`.

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --distribution gev --estimator mle --return-periods 2 10 100
```

Output (key lines):

```text
Distribution: gev
Estimator: mle
loc: 24.36015379   scale: 12.20988838   shape: 0.04170817553
AIC: 88.25748615   BIC: 89.16524143
...
 100.0  0.99  5.071081  86.277487
```

GEV adds a shape `xi`. Here `xi ≈ 0.042`, close to Gumbel's zero, so the
100-year estimate (86.3 mm) is only slightly larger than Gumbel MLE's 81.9 mm.
A larger positive `xi` would produce a heavier tail and much larger long-return
estimates. Remember: SciPy's `genextreme` uses `c = −xi`.

Log-Normal (same command with `--distribution lognormal`):

```text
loc: 0   scale: 28.20229073   shape: 0.5152142294
 100.0  0.99  3.315364  93.500869
```

Here `loc = 0` is a fixed threshold, `scale = exp(mu)` and `shape = s` are the
mean and standard deviation of `log(x)`. Log-Normal and Gamma reject zero or
negative observations — use them only for strictly positive data.

## 6. Compare distributions

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow --compare --estimator mle
```

The table is appended to the normal report:

```text
Distribution comparison (AIC/BIC only when the estimator is MLE):
     family method  n_parameters       loc     scale     shape  log_likelihood likelihood_label       aic       bic  ks_statistic  ad_statistic  chi2_statistic  chi2_n_bins  chi2_df
      gamma    mle           2.0  0.000000  7.772463  4.117100      -40.910932        maximised 85.821864 86.427034      0.114257      0.184152             2.6          9.0      6.0
        gev    mle           3.0 24.360154 12.209888  0.041708      -41.128743        maximised 88.257486 89.165241      0.122632      0.202466             2.6          9.0      5.0
     gumbel    mle           2.0 24.636922 12.453431  0.000000      -41.132451        maximised 86.264902 86.870072      0.122896      0.207438             2.6          9.0      6.0
  lognormal    mle           2.0  0.000000 28.202291  0.515214      -40.951693        maximised 85.903385 86.508555      0.118623      0.188350             2.6          9.0      6.0
 lognormal3    mle           3.0  3.775132 23.782868  0.609926      -40.934867        maximised 87.869734 88.777489      0.124670      0.194559             2.6          9.0      5.0
logpearson3    mle           3.0  1.450284  0.272094 -1.509085      -40.729203        maximised 87.458407 88.366162      0.139490      0.252562             0.8          9.0      5.0
     normal    mle           2.0 32.000000 15.491933  0.000000      -41.592580        maximised 87.185160 87.790330      0.140697      0.271191             2.6          9.0      6.0
   pearson3    mle           NaN       NaN       NaN       NaN             NaN           failed       NaN       NaN           NaN           NaN             NaN          NaN      NaN
```

`pearson3` shows `failed` with missing statistics: on this small sample the
likelihood keeps rising towards `|skew| = 2`, so there is no interior maximum.
The other seven families are still compared; no number is invented for the
failed one.

Lower AIC/BIC is better, but **AIC/BIC are comparable only when every model
was fitted by MLE on the same sample**. With ten observations the differences
are tiny; do not read too much into ranking. KS, AD and chi-square show how far
each fitted curve sits from the data — here all are similar. The chi-square
columns also show the bins used (`chi2_n_bins`) and degrees of freedom
(`chi2_df = bins − 1 − parameters`).

### Choosing a model (guided, not automatic)

```bash
python3 -m hydro_freq.cli select tutorial.csv -c flow -e mle -T 10 50 100
```

The default reports ΔAIC/ΔBIC, raw KS/AD/chi-square statistics and the GEV shape
quickly; p-values are shown as `—` and the header says `Bootstrap: off (p-values
not calibrated)`. To add calibrated p-values (much slower), pass `-n 300 -s 7`
and optionally `-w 4` to spread the bootstrap across four CPU workers. The tool
**does not pick a model**.
A sensible decision process:

1. Follow local hydrological practice unless the data clearly says otherwise.
2. Compare only MLE fits on the same sample.
3. ΔAIC < 2 means essentially tied; > 10 is strong evidence.
4. Trust Anderson–Darling over KS for tail behaviour, but remember a high
   p-value is "no evidence against", not proof.
5. Prefer the simpler model when GEV ξ ≈ 0 or the record is short.
6. Decide using the return periods you actually design for, and record the
   choice and its settings in a saved project.

## 7. Check the fit properly

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --diagnostics --bootstrap 300 --seed 7
```

```text
Goodness of fit (bootstrap-calibrated):
  ks: statistic=0.116888, p=0.983389 (bootstrap n=300, successful=300, failed=0, skipped=0, seed=7, refit=mom)
  anderson_darling: statistic=0.191065, p=0.906977 (bootstrap n=300, successful=300, failed=0, skipped=0, seed=7, refit=mom)
  chi2: statistic=2.6, p=0.986711 (bootstrap n=300, successful=300, failed=0, skipped=0, seed=7, refit=mom, bins=9, df=6, expected<5)
```

The high p-values mean the observed distance is *smaller* than almost all
distances from 300 simulated histories — no evidence against the fit. They are
**not** naive `scipy.stats.kstest` p-values: each replicate is simulated from
the fitted distribution, refitted with the same estimator, and compared. The
seed and replicate count are printed so you can reproduce the result exactly.

Chi-square uses equal-probability bins: inner edges are fitted quantiles, so
each bin has expected count `n/k`. With ten observations there are nine bins
and only about one observation per bin, hence `expected<5` in the output — the
bootstrap p-value is still valid, but a textbook chi-square table value would
not be. Use `--n-bins 5` to set the bin count explicitly; it is recorded in a
saved project only when you set it.

## 8. Quantify uncertainty

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --intervals --return-periods 10 100 --confidence-level 0.9 \
    --bootstrap 300 --seed 7
```

```text
Quantile intervals (parametric bootstrap percentile, 90%, refit=mom, bootstrap n=300, successful=300, failed=0, skipped=0, seed=7):
 return_period_years  quantile     lower      upper
                10.0 53.303229 38.350460  69.138512
               100.0 83.221581 54.938673 112.295524
```

Read it as: the 10-year estimate is 53.3 mm, with a 90% bootstrap percentile
interval of 38.4–69.1 mm. All 300 refits succeeded. If fewer than 90% succeed,
the analysis raises an error instead of reporting an unreliable interval.

## 9. Make plots

```bash
python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --plot tutorial_frequency.png --plot-kind frequency

python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --plot tutorial_return.svg --plot-kind return-period --intervals --bootstrap 300 --seed 7

python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --plot tutorial_compare.png --plot-kind comparison --estimator mle

python3 -m hydro_freq.cli tutorial.csv --value-column flow \
    --plot tutorial_qq.png --plot-kind qq
```

- **frequency**: empirical points + fitted curve on a probability axis.
- **return-period**: fitted quantiles vs T (log axis), with a band if intervals were requested.
- **comparison**: all five fitted curves overlaid.
- **qq**: fitted theoretical quantiles vs observed values; points near the dashed line mean a good fit.

Supported suffixes: `.png`, `.svg`, `.pdf`, `.jpg`, `.jpeg`. Plotting never
calls `show()` and does not add anything to stdout.

## 10. The same workflow in Python

```python
import numpy as np
from hydro_freq.estimation import fit_distribution
from hydro_freq.analysis import return_period_table
from hydro_freq.comparison import compare_distributions
from hydro_freq.diagnostics import goodness_of_fit
from hydro_freq.uncertainty import bootstrap_quantile_intervals
from hydro_freq.plots import plot_frequency_curve, save_plot

ams = np.array([12.0, 15.0, 18.0, 22.0, 27.0,
                31.0, 38.0, 45.0, 52.0, 60.0])

fit = fit_distribution(ams, "gumbel", "mom")
print(f"fit: family={fit.family} method={fit.method} "
      f"loc={fit.loc:.4f} scale={fit.scale:.4f}")
print(return_period_table(fit, [2, 10, 100]).to_string(index=False))
```

```text
fit: family=gumbel method=mom loc=24.6522 scale=12.7324
 return_period_years  non_exceedance_probability  reduced_variate  quantile
                 2.0                        0.50         0.366513 29.317249
                10.0                        0.90         2.250367 53.303229
               100.0                        0.99         4.600149 83.221581
```

```python
print(compare_distributions(ams, estimator="mle")[["family", "aic", "ks_statistic"]].to_string(index=False))

gof = goodness_of_fit(ams, fit, n_bootstrap=300, random_state=7, n_bins=5)
for name, result in gof.items():
    print(name, round(result.statistic_value, 6), round(result.p_value, 6),
          result.n_successful, result.n_failed, result.n_skipped)
    if result.n_bins is not None:
        print("  chi-square bins:", result.n_bins, "df:", result.degrees_of_freedom)

ci = bootstrap_quantile_intervals(
    fit, [10, 100], confidence_level=0.9, n_bootstrap=300, random_state=7
)
print("lower", np.round(ci.lower, 3), "upper", np.round(ci.upper, 3))

save_plot(plot_frequency_curve(ams, fit), "tutorial_python_plot.png")
```

```text
   family       aic  ks_statistic
    gamma 85.821864      0.114257
      gev 88.257486      0.122632
   gumbel 86.264902      0.122896
lognormal 85.903385      0.118623
   normal 87.185160      0.140697
ks 0.116888 0.983389 300 0 0
anderson_darling 0.191065 0.906977 300 0 0
lower [38.35  54.939] upper [ 69.139 112.296]
```

## 11. Reproducibility checklist

Record these with every analysis you share:

- the exact AMS values (and imported/active counts if a CSV was used),
- distribution family and estimator name,
- return periods requested,
- plotting-position formula if empirical positions were reported,
- bootstrap replicate count, random seed, confidence level,
- successful/failed/skipped replicate counts,
- package version (`python3 -c "import importlib.metadata as m; print(m.version('hydro-freq'))"`).

Randomised results are identical only when the sample, estimator, settings and
seed are identical.

Instead of recording those by hand, save a project. The CLI JSON output contains
a `fingerprint` (SHA-256 of the data, settings and engine version):

```bash
python3 -m hydro_freq.cli tutorial.csv --year-column year --value-column flow \
    --estimator mle --return-periods 10 100 --bootstrap 300 --seed 7 \
    --save-project tutorial_project.json --json
```

```json
"project": {
  "config": {
    "confidence_level": 0.95, "diagnostics": false, "intervals": false,
    "family": "gumbel", "estimator": "mle", "n_bootstrap": 300,
    "plotting_position": null, "random_state": 7,
    "return_periods": [10.0, 100.0]
  },
  "engine_version": "0.1.0",
  "fingerprint": "…",
  "schema_version": 1
}
```

Rerun the exact same analysis later with:

```bash
python3 -m hydro_freq.cli --project tutorial_project.json --json
```

Adding another analysis option (for example `--estimator mom`) is rejected, so
settings cannot be changed silently. In Python:

```python
from hydro_freq.project import load_project, run_project

project = load_project("tutorial_project.json")
result = run_project(project)
print(result.fingerprint)
```

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CSV has 2 numeric columns; specify value_column explicitly` | Add `--value-column flow`. |
| Reports one fewer observation than the file has lines | The file has no header; pandas used the first value as the column name. Add a header line such as `flow`. |
| `requires at least 3 observations` | Provide a longer AMS. |
| `contains NaN or infinite values at indices [...]` | Fix the CSV; nothing is removed automatically. |
| `Strictly positive observations` | Log-Normal/Gamma cannot use zero or negative data. |
| `bootstrap fits succeeded ... at least 90%` | Too many refits failed; increase sample size or change estimator/distribution. |
| `invalid choice: 'gev'` for `--estimator` | GEV is a *distribution*, not an estimator; use `--distribution gev --estimator mle`. |
| Unsupported plot suffix | Use `.png`, `.svg`, `.pdf`, `.jpg` or `.jpeg`. |

## 13. Next steps

- [`../notebooks/README.md`](../notebooks/README.md) — the interactive beginner-to-advanced series.
- [`cheat-sheet.md`](cheat-sheet.md) — one-page printable summary for presentations.
- [`nerd-tutorial.md`](nerd-tutorial.md), [`presentation.md`](presentation.md) and
  [`demo.cast`](demo.cast) — CLI-first tutorial, terminal slide deck and recording.
- [`concepts.md`](concepts.md) — explains the ideas behind every step here.
- [`../README.md`](../README.md) — full API and CLI reference, conventions and limitations.
- [`spec.md`](spec.md) / [`testing.md`](testing.md) — exact rules and verification protocol.
- `examples/hyfran_reference.json` and `python3 -m hydro_freq.compare` — the recorded HYFRAN comparison.
- `examples/gumbel_notebook_example.ipynb` — the same workflow as a notebook.

<!-- BEGIN GENERATED FACTS -->
Run `python3 -m pytest` at any time: 721 automated tests
cover every module used above, including execution of all twelve tutorial
notebooks. Verified reference values: GEV MLE: loc=43.8002, scale=14.5090, xi=0.255857; T=10/50/100 = 87.95/140.98/171.08 mm; chi-square 3.3188 (df=6, HYFRAN printed 3.32); Gumbel at T=100: MoM 133.19 mm, MLE 122.17 mm.
Provenance and deliberate differences: `docs/decisions.md`.
<!-- END GENERATED FACTS -->
