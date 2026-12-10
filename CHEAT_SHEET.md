# Hydro-Freq — one-page cheat sheet

**Question:** given 69 annual peak flows, how big is the 100-year flood?
**Pipeline:** CSV → fit curve → read quantiles → test fit → save settings.
**Validated against real HYFRAN screenshots** (Gumbel + GEV only).

## Numbers to remember

| Item | Value |
|---|---|
| `q = 1 − 1/T` | 100-year = **1% exceedance in any one year** |
| GEV MLE | `loc=43.8002`, `scale=14.5090`, `xi=+0.255857` |
| HYFRAN labels | `u=43.8002`, `alpha=14.509`, `k=−0.255857 = −xi` |
| T = 10 / 50 / 100 | **87.9 / 141.0 / 171.1 mm** |
| Gumbel at T = 100 | **122 mm** — forced `xi = 0`, too light a tail |
| χ² | `3.3188`, 10 bins, `df=6` — HYFRAN printed `3.32` |
| AIC / BIC | `613.19 / 619.89` (GEV MLE) |

## Commands (run from `notebooks/`)

```bash
# 1. The headline fit
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100

# 2. Fit quality + uncertainty (90%, 300 refits, seed 7)
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100 \
  --diagnostics --intervals --confidence-level 0.9 -n 300 -s 7 --n-bins 10

# 3. All families, MLE on the same sample
hydro-freq compare my_data.csv -c flow -e mle

# 4. HYFRAN reference check
hydro-freq hyfran

# 5. Replay an exact saved analysis
hydro-freq project run case_study.json
```

## Expected highlights

```text
Goodness of fit (bootstrap-calibrated):
  ks                 statistic=0.0535  p=0.847
  anderson_darling   statistic=0.2064  p=0.791
  chi2               statistic=3.3188  p=0.907   10 bins, df=6

90% intervals:  10y [76.2, 101.2]  50y [109.3, 191.4]  100y [123.7, 253.7]

Fingerprint: fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a
```

## Model ranking (ΔAIC from best)

```text
lognormal3  0.00   gev  1.74   logpearson3  1.76
gumbel      5.28   normal  28.66
```

ΔAIC < 2 = tied. The tool **never auto-selects**; the analyst decides.

## Four likely questions

- **Why GEV?** Positive `xi ≈ 0.256` gives a heavy tail: 171 mm vs Gumbel's 122 mm at 100 years.
- **What is `xi` physically?** Tail shape. `xi = 0` → Gumbel; `xi > 0` → unbounded, heavier tail. SciPy uses `c = −xi`.
- **Why bootstrap p-values?** Parameters came from this same sample; textbook tables are too optimistic.
- **Exactly HYFRAN?** No. Gumbel MLE: ours is the exact solution with higher likelihood. GEV MoM: different moment convention. GEV MLE matches to printed precision.

## Gotcha + closing

A headerless CSV makes pandas eat the first value as the column name → 68 instead of 69. **Always check the counts.**

> "I didn't clone HYFRAN — I understood it, then proved exactly where I agree and where I don't."

`hydro-freq --help` · `presentation.md` · `NERD_TUTORIAL.md` · `notebooks/README.md`
