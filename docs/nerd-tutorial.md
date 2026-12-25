# Hydro-Freq — the terminal tutorial

For people who would rather type commands than click through notebooks. Everything below was actually run against `notebooks/my_data.csv`.

The notebook course is in [`../notebooks/README.md`](../notebooks/README.md). This file is the CLI cheat sheet with the *why* attached. For exactly what was verified against HYFRAN and where we deliberately differ, see [`decisions.md`](decisions.md) or run `hydro-freq explain decisions`.

## 0. Setup

```bash
cd /path/to/Hydro-Freq
hydro-freq --version          # hydro-freq 0.1.0
python3 -c "import numpy, scipy, pandas, matplotlib; print('libraries OK')"
```

No virtual environment. `hydro-freq` is the installed entry point; from the repo you can also use `python3 -m hydro_freq.cli`.

Unix conventions: **stdout is data**, **stderr is errors**, exit codes are `0` success, `1` data/runtime error, `2` usage error. Add `-j` for one clean JSON document.

The default text view is polished and short. Add `-V` / `--verbose` for the full technical report; `-j` returns the complete JSON document.

Short flags: `-c` value column, `-V` verbose, `-d` distribution, `-e` estimator, `-T` return periods, `-n` bootstrap replicates, `-s` seed, `-p` plot path, `-P` saved project, `-S` save project, `-o` output file, `-j` JSON, `-q` quiet.

## 1. Know your data

```bash
cd notebooks
head -3 my_data.csv
```

```text
flow
93.3
92.5
```

**Always include a header.** A headerless file is read with `header=0`, so the first value becomes the column name:

```text
columns: ['93.3']    rows: 68
```

The CLI then honestly reports `active=68, imported=68`. Nothing was dropped by the statistics — the number was consumed as a label when the CSV was read. There is no `--no-header` switch; add the line.

Other rules: name the value column if there are two numeric columns; exclusions require an explicit inclusion column; blanks, NaN and inf raise errors instead of being silently removed; at least 3 observations.

## 2. Fit a distribution

```bash
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100
```

```text
  HYDRO-FREQ — Frequency Analysis                                        my_data
  GEV · Maximum Likelihood · 69 observations

  DATASET ────────────────────────────────────────────────────────────────────
  Observations     69 active  ·  69 imported  ·  0 excluded

  PARAMETERS ─────────────────────────────────────────────────────────────────
  Location         43.8002
  Scale            14.5090
  Shape (xi)       0.255857
  Log-likelihood   -303.5931
  Fit criteria     AIC 613.19   BIC 619.89

  RETURN PERIODS ─────────────────────────────────────────────────────────────
  Period   Exceedance   Quantile   Size
  ──────   ──────────   ────────   ────
  10 yr         10.0%      87.95   ██████▏
  50 yr          2.0%     140.98   █████████▉
  100 yr         1.0%     171.08   ████████████

  NOTES ──────────────────────────────────────────────────────────────────────
  ! GEV shape is reported as xi; scipy.stats.genextreme uses c = -xi, and
    xi = 0 reduces to Gumbel.

  LEARN MORE ─────────────────────────────────────────────────────────────────
  hydro-freq explain return-period   hydro-freq explain loc
  hydro-freq explain scale   hydro-freq explain xi

  fingerprint  8e9321b2485b803a9164469bad82517e9004dd0e4fee921154ffeb160cfb9dc0
```

Reading it:

- `loc` = position, `scale` = spread, `shape` = tail shape (`xi`). HYFRAN calls them `u`, `alpha`, `k`.
- `q = 1 − 1/T`. For T = 100, `q = 0.99`: a 1% exceedance chance in any single year.
- `quantile` is the estimated event size in your units (mm here).
- The warning is informational: SciPy's `genextreme` shape is `c = −xi`, and HYFRAN's `k = −xi`. Never pass our `xi` to SciPy without negating it.
- `xi = 0` is exactly Gumbel — GEV contains Gumbel as a special case.

Estimators: `mle` (standard; needed for AIC/BIC), `mom` (matches moments), `pwm` (L-moments, often steadier for skewed records). The tool never substitutes one for another.

## 3. Test the fit

```bash
hydro-freq analyze my_data.csv -c flow -d gev -e mle \
  --diagnostics --intervals --confidence-level 0.9 -n 300 -s 7 --n-bins 10
```

```text
  HYDRO-FREQ — Frequency Analysis                                        my_data
  GEV · Maximum Likelihood · 69 observations

  DATASET ────────────────────────────────────────────────────────────────────
  Observations     69 active  ·  69 imported  ·  0 excluded

  PARAMETERS ─────────────────────────────────────────────────────────────────
  Location         43.8002
  Scale            14.5090
  Shape (xi)       0.255857
  Log-likelihood   -303.5931
  Fit criteria     AIC 613.19   BIC 619.89

  RETURN PERIODS ─────────────────────────────────────────────────────────────
  Period   Exceedance   Quantile   Size
  ──────   ──────────   ────────   ────
  10 yr         10.0%      87.95   ██████▏
  50 yr          2.0%     140.98   █████████▉
  100 yr         1.0%     171.08   ████████████

  GOODNESS OF FIT ────────────────────────────────────────────────────────────
  Test               Statistic        p
  ────────────────   ─────────   ──────
  KS                    0.0535   0.8472
  Anderson-Darling      0.2064   0.7907
  Chi-square            3.3188   0.9070

  bootstrap n=300, successful=300, failed=0, seed=7

  UNCERTAINTY (90% BOOTSTRAP PERCENTILE) ─────────────────────────────────────
  Period   Estimate          Interval   Range
  ──────   ────────   ───────────────   ─────
  10 yr       87.95    76.16 – 101.21   ├━●━─────────────┤
  50 yr      140.98   109.27 – 191.40   ├───━━●━━━━━─────┤
  100 yr     171.08   123.73 – 253.65   ├────━━━━●━━━━━━━┤

  percentile intervals, refit=mle, n=300, seed=7

  NOTES ──────────────────────────────────────────────────────────────────────
  ! GEV shape is reported as xi; scipy.stats.genextreme uses c = -xi, and
    xi = 0 reduces to Gumbel.
  ! Bootstrap results are parametric-bootstrap percentile results from the
    fitted model; they are not claimed to be HYFRAN intervals.

  LEARN MORE ─────────────────────────────────────────────────────────────────
  hydro-freq explain return-period   hydro-freq explain loc
  hydro-freq explain scale   hydro-freq explain xi   hydro-freq explain p-value
  hydro-freq explain chi-square   hydro-freq explain bootstrap
  hydro-freq explain intervals

  fingerprint  fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a
```

Why bootstrap instead of `scipy.stats.kstest`: the parameters were estimated from this same sample, so textbook p-values are too optimistic. Each replicate is simulated from the fitted curve, **refitted with the same estimator**, and compared. The seed and replicate count are printed so the result is reproducible.

Chi-square uses equal-probability bins (inner edges at fitted quantiles), expected count `n/k`, `df = k − 1 − n_parameters`. With 69 values and 10 bins the expected count is 6.9, so the `expected<5` flag is not raised. `--n-bins` is optional; omit it and the tool chooses 10 (or fewer for short samples).

A high p-value means "no evidence against", not proof. Prefer Anderson–Darling for tail behaviour.

## 4. Compare every family

```bash
hydro-freq compare my_data.csv -c flow -e mle
```

Note: `compare` has no `-d` flag. It runs a normal analysis with the **default family (Gumbel)** as the headline, then appends the comparison. The polished default summarises that table; add `-V` to print all columns. To put GEV at the top instead:

```bash
hydro-freq analyze my_data.csv -c flow -d gev -e mle --compare -T 10 50 100
```

Ranking by AIC on these 69 values:

```text
family          AIC      delta_AIC
lognormal3    611.45          0.00
gev           613.19          1.74
logpearson3   613.21          1.76
gumbel        616.73          5.28
normal        640.11         28.66
```

`AIC = 2k − 2 logL`, `BIC = k ln(n) − 2 logL`. **Lower is better, but only when every model was fitted by MLE on the same sample.** ΔAIC < 2 means tied; > 10 is strong evidence against. The table rows are alphabetical, not ranked — sort them yourself.

`likelihood_label` is `maximised` only for MLE. With `mom`/`pwm` the likelihood is merely *evaluated at the estimate* and AIC/BIC are blank.

Guided evidence without automatic selection. The default run is fast: ΔAIC/ΔBIC and raw KS/AD/chi-square statistics, with `p = —` and `Bootstrap: off (p-values not calibrated)`.

```bash
hydro-freq select my_data.csv -c flow -e mle -T 10 50 100
```

Bootstrap p-values are opt-in and take seconds to minutes. `-w` only spreads that slow path across CPU workers; it never changes the numbers (`-j` is still JSON).

```bash
hydro-freq select my_data.csv -c flow -e mle -T 10 50 100 -n 300 -s 7 --n-bins 10 -w 4
```

## 5. Validate against HYFRAN

```bash
hydro-freq hyfran --json
```

GEV MLE on the reference sample reproduces the screenshot parameters (`u=43.8002, alpha=14.509, k=−0.255857`) and chi-square (`3.3188` vs `3.32`, 10 classes, df=6). Two differences are documented, not hidden: our Gumbel MLE is the exact solution with higher likelihood than HYFRAN's printed fit, and GEV MoM uses a different moment convention.

The convenience `_Numeric/` files that accompanied the screenshots were **hardcoded approximations**, not references, and are not redistributed.

## 6. Save and replay a project

```bash
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100 \
  -n 300 -s 7 --save-project case_study.json

hydro-freq project show case_study.json -j
hydro-freq project run case_study.json
```

The fingerprint is a SHA-256 hash of data + settings + engine version:

```text
Fingerprint: fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a
```

Same fingerprint -> same numbers. Change a seed, a bin count, a return period or one observation -> a different fingerprint. Adding analysis options to `project run` is rejected, so settings cannot change silently.

## 7. Plots and other I/O

```bash
hydro-freq plot -p freq.png --plot-kind frequency my_data.csv -c flow
hydro-freq plot -p ret.svg --plot-kind return-period my_data.csv -c flow -T 10 50 100
hydro-freq plot -p comp.png --plot-kind comparison my_data.csv -c flow -e mle
hydro-freq plot -p qq.png --plot-kind qq my_data.csv -c flow

echo 'flow
12
15
18' | hydro-freq analyze - -c flow

hydro-freq analyze my_data.csv -c flow -e mle -j > result.json
```

Suffixes: `.png`, `.svg`, `.pdf`, `.jpg`, `.jpeg`. Plotting never calls `show()` and never writes to stdout.

## 8. Quick reference

<!-- BEGIN GENERATED FACTS -->
Verification: `662 tests passing` — GEV MLE: loc=43.8002, scale=14.5090, xi=0.255857; T=10/50/100 = 87.95/140.98/171.08 mm; chi-square 3.3188 (df=6, HYFRAN printed 3.32); Gumbel at T=100: MoM 133.19 mm, MLE 122.17 mm.

| Item | Canonical value |
|---|---|
| Tests | `python3 -m pytest` (662 passing) |
| GEV MLE | `loc=43.8002, scale=14.5090, xi=+0.255857` |
| HYFRAN labels | `u=43.8002, alpha=14.509, k=-0.255857` |
| GEV T=10 / 50 / 100 | `87.95 / 140.98 / 171.08 mm` |
| Gumbel T=100 | MoM `133.19 mm`; MLE `122.17 mm` |
| χ² | `3.3188`, 10 bins, `df=6` — HYFRAN `3.32` |
| AIC / BIC | `613.19 / 619.89` (GEV MLE) |

Full provenance: `docs/decisions.md` or `hydro-freq explain decisions`.
<!-- END GENERATED FACTS -->

| Task | Command |
|---|---|
| Fit GEV MLE | `hydro-freq analyze data.csv -c flow -d gev -e mle -T 10 100` |
| Fit Gumbel PWM | `hydro-freq analyze data.csv -c flow -d gumbel -e pwm -T 100` |
| Diagnostics | `... --diagnostics -n 300 -s 7 --n-bins 10` |
| Intervals | `... --intervals --confidence-level 0.9 -n 300 -s 7` |
| All families | `hydro-freq compare data.csv -c flow -e mle` |
| Guided choice (fast) | `hydro-freq select data.csv -c flow -e mle` |
| Guided choice (calibrated) | `hydro-freq select data.csv -c flow -e mle -n 300 -s 7 -w 4` |
| HYFRAN check | `hydro-freq hyfran --json` |
| Project | `... --save-project p.json` then `hydro-freq project run p.json` |
| Plot | `hydro-freq plot -p out.png --plot-kind frequency data.csv -c flow` |

## 9. If something fails

| Message | Cause / fix |
|---|---|
| `CSV has 2 numeric columns; specify value_column explicitly` | Add `-c flow`. |
| Reports one fewer row than the file has lines | Headerless CSV; add a `flow` line. |
| `requires at least 3 observations` | Provide a longer AMS. |
| `contains NaN or infinite values at indices [...]` | Fix the CSV; nothing is removed automatically. |
| `Strictly positive observations` | Log-Normal / Gamma cannot use zero or negative data. |
| `invalid choice: 'gev'` for `--estimator` | GEV is a distribution, not an estimator: use `-d gev -e mle`. |
| `n_bins must be smaller than the sample size` | Lower `--n-bins`. |

## 10. Go deeper

- `presentation.md` — a 15-slide terminal deck (requires the `slides` tool).
- `demo.cast` — asciinema recording (`asciinema play demo.cast`).
- `notebooks/00_quickstart.ipynb` — the beginner path.
- `concepts.md`, `../README.md`, `spec.md`, `testing.md`.
