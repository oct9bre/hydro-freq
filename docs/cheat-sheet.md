# Hydro-Freq — one-page cheat sheet

**Question:** given 69 annual peak flows, how big is the 100-year flood?
**Pipeline:** CSV → fit curve → read quantiles → test fit → save settings.
**Validated against real HYFRAN screenshots** (Gumbel + GEV only).

<!-- BEGIN GENERATED DECISIONS -->
## Decisions at a glance

Full table with evidence: `docs/decisions.md` or `hydro-freq explain decisions`.

| Topic | Status | Hydro-Freq | HYFRAN / alternative |
|---|---|---|---|
| GEV MLE parameters | Matched | loc=43.8002, scale=14.5090, xi=+0.255857 | HYFRAN: u=43.8002, alpha=14.509, k=-0.255857 |
| Gumbel MLE | Deliberate difference | loc=45.9299, scale=16.5729; T=100 = 122.17 mm; logL=-306.3638 | HYFRAN prints u=45.8308, alpha=16.7675; X100=123 mm; logL=-306.3741 |
| GEV MoM | Deliberate difference | population variance (ddof=0) and biased skewness | HYFRAN uses sample variance (ddof=1) and bias-corrected skewness |
| Chi-square statistic and bins | Matched | X2=3.3188; 10 equal-probability bins; df=6 | HYFRAN: X2=3.32; 10 classes; ddl=6 |
| Goodness-of-fit p-values | Deliberate difference | bootstrap-calibrated; parameters refit from each simulated sample | HYFRAN reports asymptotic chi-square p=0.7679 |
| Bootstrap quantile intervals | Not verified | percentile intervals from our own parametric bootstrap | HYFRAN uncertainty settings not recorded in the supplied result |

Screenshots are ground truth; `_Numeric/` files are hardcoded approximations.
<!-- END GENERATED DECISIONS -->

<!-- BEGIN GENERATED FACTS -->
## Numbers to remember

| Item | Value |
|---|---|
| `q = 1 − 1/T` | 100-year = **1% exceedance in any one year** |
| GEV MLE | `loc=43.8002`, `scale=14.5090`, `xi=+0.255857` |
| HYFRAN labels | `u=43.8002`, `alpha=14.509`, `k=-0.255857 = −xi` |
| T = 10 / 50 / 100 | **87.95 / 140.98 / 171.08 mm** |
| Gumbel MoM (default) at T = 100 | **133.19 mm** — `xi = 0`, lighter tail than GEV |
| Gumbel MLE at T = 100 | **122.17 mm** — exact solution; HYFRAN printed 123 mm |
| χ² | `3.3188`, 10 bins, `df=6` — HYFRAN printed `3.32` |
| AIC / BIC | `613.19 / 619.89` (GEV MLE) |

Snapshot fingerprint from the recorded run (`-d gev -e mle -T 10 50 100 --diagnostics --intervals --confidence-level 0.9 -n 300 -s 7 --n-bins 10`):
`fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a`. This is evidence of one historical run, not a live value.
<!-- END GENERATED FACTS -->

## Commands (run from `notebooks/`)

```bash
# 1. The headline fit
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100

# 2. Fit quality + uncertainty (90%, 300 refits, seed 7)
hydro-freq analyze my_data.csv -c flow -d gev -e mle -T 10 50 100 \
  --diagnostics --intervals --confidence-level 0.9 -n 300 -s 7 --n-bins 10

# 3. All families, MLE on the same sample
hydro-freq compare my_data.csv -c flow -e mle -V

# 4. HYFRAN reference check
hydro-freq hyfran

# 5. Replay an exact saved analysis
hydro-freq project run case_study.json

# 6. Plot straight to a kitty terminal (PNG on stdout, no text report)
hydro-freq analyze my_data.csv -c flow -d gev -e mle -p - | icat -
```

## Expected highlights

```text
  GOODNESS OF FIT ────────────────────────────────────────────────────────────
  Test               Statistic        p
  ────────────────   ─────────   ──────
  KS                    0.0535   0.8472
  Anderson-Darling      0.2064   0.7907
  Chi-square            3.3188   0.9070

  bootstrap n=300, successful=300, failed=0, skipped=0, seed=7

  UNCERTAINTY (90% BOOTSTRAP PERCENTILE) ─────────────────────────────────────
  Period   Estimate          Interval   Range
  ──────   ────────   ───────────────   ─────
  10 yr       87.95    76.16 – 101.21   ├━●━─────────────┤
  50 yr      140.98   109.27 – 191.40   ├───━━●━━━━━─────┤
  100 yr     171.08   123.73 – 253.65   ├────━━━━●━━━━━━━┤

  percentile intervals, refit=mle, n=300, successful=300, failed=0, skipped=0, seed=7

  fingerprint  fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a
```

Add `-V` / `--verbose` for the full technical report (reduced variate, full precision, AIC/BIC).

## Model ranking (ΔAIC from best)

```text
lognormal3  0.00   gev  1.74   logpearson3  1.76
gumbel      5.28   normal  28.66
```

ΔAIC < 2 = tied. The tool **never auto-selects**; the analyst decides.
`select` is fast by default (p-values shown as `—`); add `-n 300 -w 4` when you want calibrated p-values.

## Four likely questions

- **Why GEV?** Positive `xi ≈ 0.256` gives a heavy tail: 171 mm at 100 years vs Gumbel MoM's 133 mm (122 mm with Gumbel MLE).
- **What is `xi` physically?** Tail shape. `xi = 0` → Gumbel; `xi > 0` → unbounded, heavier tail. SciPy uses `c = −xi`.
- **Why bootstrap p-values?** Parameters came from this same sample; textbook tables are too optimistic.
- **Exactly HYFRAN?** No. Gumbel MLE: ours is the exact solution with higher likelihood. GEV MoM: different moment convention. GEV MLE matches to printed precision.

## Gotcha + closing

A headerless CSV makes pandas eat the first value as the column name → 68 instead of 69. **Always check the counts.**

> "I didn't clone HYFRAN — I understood it, then proved exactly where I agree and where I don't."

Stuck on a word? `hydro-freq explain <term>` (or `explain --list`) answers instantly.

`hydro-freq --help` · `presentation.md` · `nerd-tutorial.md` · `../notebooks/README.md`
