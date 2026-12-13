---
author: Hans
date: December 10, 2026
paging: Slide %d / %d
---

# Hydro-Freq

**Flood-frequency analysis you can explain**

A small Python engine + Unix CLI for annual maximum series.

Eight distributions. Three estimators. Bootstrap diagnostics. Reproducible projects.

Built to understand the maths, not to click buttons.

---

## One question

> Given 69 years of annual peak flows, how big is the **100-year flood**?

A 100-year flood means a **1% chance of being exceeded in any one year** — not one flood per century.

Everything in this talk is one pipeline:

```text
CSV -> fit a curve -> read quantiles -> test the fit -> save the settings
```

---

## The data

`notebooks/my_data.csv` — 69 annual maxima (mm), one per year.

```text
flow
93.3
92.5
...
```

Gotcha: without the header, pandas uses `93.3` as the **column name** and only 68 values are analysed.

The CLI reports `active=68, imported=68` — it cannot know. Always check counts.

---

## The engine

```text
data.py          validate, load, explicit exclusions
estimation/      8 families x MLE / MoM / PWM
analysis.py      q = 1 - 1/T, quantiles
diagnostics.py   KS, Anderson-Darling, chi-square + bootstrap p-values
uncertainty.py   bootstrap percentile intervals
project.py       SHA-256 fingerprint of data + settings
cli.py           text / JSON, exit codes 0 / 1 / 2
```

Production maths lives in importable modules, not notebooks.

---

## Let's run it live

This slide has a real bash command.

**Press `Ctrl+E` to execute it inside the terminal.** The default view is the short, readable summary; add `-V` for the full technical report.

```bash
hydro-freq analyze notebooks/my_data.csv -c flow -d gev -e mle -T 10 50 100
```

GEV + maximum likelihood. The parameter `xi` is the tail shape.

---

## What the fit says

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

  fingerprint  8e9321b2485b803a9164469bad82517e9004dd0e4fee921154ffeb160cfb9dc0
```

`q = 1 - 1/T`. Quantile = `loc + scale * reduced_variate`.

---

## Why the shape matters

Gumbel forces `xi = 0`. GEV estimates it from the data.

```text
                 xi     100-year flood
Gumbel          0.000       122.2 mm
GEV             0.256       171.1 mm
```

Positive `xi` means a heavy, unbounded tail. The 49 mm difference is a **design decision**, not a rounding error.

SciPy uses `c = -xi`; HYFRAN prints `k = -xi`. Our `xi = +0.256` matches `k = -0.256`.

---

## How sure are we?

90% parametric-bootstrap percentile intervals, 300 refits, seed 7:

```text
T (years)   estimate    lower     upper
10             87.9      76.2     101.2
50            141.0     109.3     191.4
100           171.1     123.7     253.7
```

Simulate new records from the fitted curve, refit each one, take the 5th and 95th percentiles.

Same seed + same settings = exactly the same numbers.

---

## Is the fit any good?

```text
ks                 statistic=0.0535   p=0.847
anderson_darling   statistic=0.2064   p=0.791
chi2               statistic=3.3188   p=0.907   10 bins, df=6
```

p-values are **bootstrap-calibrated**: parameters were fitted from this same sample, so textbook tables would be too optimistic.

High p = "no evidence against", not proof.

---

## Validation against HYFRAN

```text
                 HYFRAN screenshot        Hydro-Freq
u / loc                  43.8002             43.8002
alpha / scale            14.509              14.509
k / xi                  -0.255857           +0.255857
X2                          3.32               3.3188
classes / bins              10                  10
ddl / df                     6                   6
```

GEV MLE matches to the printed precision across 12 return periods (max 0.44 mm).

---

## Two honest differences

1. **Gumbel MLE** — HYFRAN prints `u=45.8308, alpha=16.7675`; our exact score-equation solution is `45.9299, 16.5729` with **higher** likelihood.

2. **GEV MoM** — HYFRAN uses `ddof=1` variance + bias-corrected skewness; our `mom` uses population moments. Reproducing theirs matches to 0.001, but we keep our documented convention.

Also: their chi-square p is asymptotic; ours is bootstrap-calibrated. The statistic matches.

---

## Is GEV actually best?

```text
family          AIC      delta_AIC
lognormal3    611.45          0.00
gev           613.19          1.74
logpearson3   613.21          1.76
lognormal     615.20          3.75
pearson3      615.40          3.96
gumbel        616.73          5.28
gamma         620.72          9.28
normal        640.11         28.66
```

Delta AIC < 2 = tied. Top three are a tie; Gumbel trails; Normal is decisively bad.

The tool **never auto-selects** — the analyst decides. Add `-V` to see the full comparison table.

---

## Reproducibility

```text
Fingerprint: fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a
```

SHA-256 of data + settings + engine version.

```bash
hydro-freq analyze notebooks/my_data.csv -c flow -d gev -e mle \
  -T 10 50 100 -n 300 -s 7 --save-project case_study.json

hydro-freq project run case_study.json
```

Same fingerprint -> same numbers. Change a seed, a bin count, one value -> different fingerprint.

---

## Handover

- **557 automated tests** — validation, SciPy cross-checks, estimators, bootstrap, CLI and notebook execution.
- **12 Jupyter notebooks** — from `00_quickstart` to `11_sensitivity`, with saved outputs.
- **No new dependencies** — NumPy, SciPy, Pandas, Matplotlib only.
- **No GUI, no database, no cloud** — a Unix-style analysis engine.

A junior can start at zero and reproduce every number in this talk.

---

## Closing

I didn't try to clone HYFRAN.

I tried to **understand** it — then prove exactly where I agree and where I don't.

```text
Questions?  (or press Ctrl+E on slide 5 again)
```

`hydro-freq --help` · `../notebooks/README.md` · `python3 -m pytest`
