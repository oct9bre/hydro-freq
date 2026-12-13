# 30-year annual-maximum analysis — Penobscot River, Maine

Generated 2026-12-13 with Hydro-Freq 0.1.0. All flows are in **m³/s**.
This is a demonstration of the tool, not a design study.

## 1. Data

| File | What it is |
|---|---|
| `ams_penobscot_30yr.csv` | Real public data: USGS gauge 01013500, WY1996–WY2025, one largest instantaneous peak per water year, cfs → m³/s (×0.028316846592). See `ams_penobscot_30yr.md`. |
| `ams_penobscot_mock_30yr.csv` | Synthetic mock: 30 draws from a Gumbel fitted to the real series (`loc`=223.0077, `scale`=68.4627), `numpy.random.default_rng(7)`. See `ams_penobscot_mock_30yr.md`. |

Both series have 30 active values, 0 excluded. The mock file is **not** observed
data; it exists to show that the same workflow runs on generated series.

## 2. Gumbel fit and return periods

Gumbel (EV1): CDF `F(x) = exp(-exp(-(x-loc)/scale))`, `q = 1 - 1/T`,
`x_T = loc + scale * y_T`, `y_T = -ln(-ln(q))`.

### Method of Moments (`-e mom`; `ddof=1`)

| Series | loc (m³/s) | scale (m³/s) | T=2 | T=10 | T=50 | T=100 |
|---|---|---|---|---|---|---|
| Real | 223.0077 | 68.4627 | 248.10 | 377.07 | 490.15 | 537.95 |
| Mock | 225.4260 | 81.2805 | 255.22 | 408.34 | 542.58 | 599.33 |

MoM parameters do not maximise the likelihood; AIC/BIC are omitted and the
log-likelihood is reported as `log_likelihood_at_estimate`.

### Maximum Likelihood (`-d gumbel -e mle`, converged)

| Series | loc | scale | loglik | AIC | BIC |
|---|---|---|---|---|---|
| Real | 226.2308 | 56.0194 | -170.208 | 344.416 | 347.218 |
| Mock | 227.5379 | 76.8549 | -177.747 | 359.494 | 362.296 |

### MLE return periods with 95% parametric-bootstrap intervals

Real series, `n=1000`, `seed=7`, 999 successful replicates
(`ams_penobscot_mle.json`):

| T (yr) | q | Quantile | 95% lower | 95% upper |
|---|---|---|---|---|
| 2 | 0.50 | 246.76 | 225.69 | 269.75 |
| 5 | 0.80 | 310.26 | 274.71 | 345.69 |
| 10 | 0.90 | 352.29 | 306.28 | 397.13 |
| 20 | 0.95 | 392.62 | 335.54 | 447.37 |
| 50 | 0.98 | 444.81 | 371.19 | 512.69 |
| 100 | 0.99 | 483.93 | 400.42 | 561.76 |

Mock series: T=100 = 581.08 m³/s, 95% CI 466.48–687.89 (997 successes).

Intervals are **bootstrap percentile** intervals, not HYFRAN intervals.
Failures are reported, never hidden.

## 3. Goodness of fit (real series, Gumbel MLE)

Bootstrap-calibrated p-values, 1000 replicates, seed 7 (not naive `kstest`):

| Statistic | Value | p-value | Successful |
|---|---|---|---|
| KS `D` | 0.1193 | 0.316 | 999/1000 |
| Anderson-Darling `A²` | 0.5428 | 0.160 | 999/1000 |
| Chi-square `X²` (10 bins, df=7) | 4.6667 | 0.811 | 999/1000 |

Chi-square flagged `low_expected_count=True`: with n=30 and 10 bins the expected
count is 3 per bin, below the usual rule-of-thumb of 5. The reported p-value is
still bootstrap-calibrated, but the asymptotic bin assumption is marginal.

On the mock series KS p=0.390, AD p=0.661, chi-square p=0.040 — the last again
with low expected counts.

## 4. Cross-family comparison (real series, MLE)

`ams_penobscot_compare.json`, ranked by AIC (lower is better):

| Family | AIC | BIC | loglik | KS `D` |
|---|---|---|---|---|
| log-Pearson III | 340.77 | 345.55 | -167.384 | 0.083 |
| lognormal3 | 341.27 | 345.48 | -167.636 | 0.085 |
| GEV | 342.36 | 346.56 | -168.179 | 0.070 |
| Pearson III | — | — | — | — |
| Gumbel | 344.42 | 347.22 | -170.208 | 0.119 |
| log-normal | 346.27 | 349.07 | -171.133 | 0.137 |
| Gamma | 349.05 | 351.85 | -172.526 | 0.153 |
| Normal | 356.63 | 359.43 | -176.314 | 0.184 |

The MLE fix changes two rows: log-Pearson III now reaches its interior optimum
(AIC 340.77, ahead of lognormal3) instead of stopping at the MoM start, and
Pearson III has no interior maximum on this series because the likelihood keeps
rising towards `|skew| = 2`. The comparison reports that family as `failed`
with missing statistics rather than inventing a number; other families are
unaffected.

`ams_penobscot_select.json` (fast mode, p-values off) reports ΔAIC=0 for
lognormal3, 1.09 for GEV, 1.64 for log-Pearson III and 3.14 for Gumbel —
differences under ~2 mean essentially tied. The tool ranks evidence; it does
not choose a distribution. GEV shape `xi≈0.33` implies a heavier tail and its
T=100 quantile differs materially from Gumbel's; see the notes in the JSON.

## 5. Reproducibility and artefacts

- `ams_penobscot_mle.json`, `ams_penobscot_mock_mle.json` — full MLE reports
  (fit, return periods, diagnostics, intervals, settings).
- `ams_penobscot_compare.json`, `ams_penobscot_select.json` — cross-family evidence.
- `ams_penobscot_return_period.svg`, `ams_penobscot_frequency.svg` — headless plots.
- `ams_penobscot_project.json` — saved project; rerun with
  `hydro-freq project run examples/ams_penobscot_project.json -j`.
  Fingerprint of the saved config/data: `85740d74d6ce04a5e2d475dfad3ab7717ff64d8f32120e232e2eb83c1e2d1a49`
  (mock project: `ff30d6ea728fd1ac7438ced55c28592017c3506cfc39986e504a3a72a645f193`).

Re-run the Gumbel MLE analysis:

```bash
PYTHONPATH=src python3 -m hydro_freq.cli analyze examples/ams_penobscot_30yr.csv \
  -c flow --year-column year -d gumbel -e mle \
  -T 2 5 10 20 50 100 --diagnostics --intervals -n 1000 -s 7 --confidence-level 0.95 -j
```

## 6. Caveats

1. Flows are instantaneous annual peaks in m³/s; a daily-mean or volume-based AMS
   would give different values.
2. The mock series is synthetic; its parameters were estimated from the real
   series, so comparing the two is not an independent validation.
3. 30 values is a short record for 100-year estimation; intervals are wide.
4. Chi-square with n=30 has low expected bin counts.
5. p-values are bootstrap-calibrated with explicit seed/replicates and are not
   HYFRAN asymptotic p-values. No exact HYFRAN compatibility is claimed.
6. Cross-family AIC/BIC are comparable only because all families were fitted by
   MLE on the same sample.
