# Hydro-Freq v1 — Testing and Verification

## General
Test formulas independently from I/O and presentation. Use fixed fixtures and tolerances. Do not use the user's coursework dataset as the only test fixture.

## Distribution reference tests
Compare `cdf`, `sf`, and `ppf` with `scipy.stats.gumbel_r`. Check `cdf(ppf(q)) ~= q`, scalar/vector inputs, invalid scale, and invalid probability domains.

## Estimator tests
- MoM: independently verify mean, sample standard deviation (`ddof=1`), scale, and location.
- MLE: compare `loc` and `scale` with `scipy.stats.gumbel_r.fit`; check optimizer success.
- PWM: independently verify sorted order statistics, b0, b1, scale, and location using `SPEC.md`.

## Return-period tests
For T = [2, 5, 10, 20, 50, 100], verify q = 1 - 1/T, quantiles against Gumbel PPF, and monotonicity.

## Plotting-position tests
Verify exact probabilities for a small known sample for Weibull, Hazen, Cunnane, and Gringorten. Check ordering and bounds.

## Diagnostics and bootstrap
Check KS/AD/chi-square statistics, explicit chi-square binning and degrees of freedom, fixed-seed reproducibility, refitting per replicate, and failed-replicate accounting. Do not assert a bootstrap p-value without fixing sample, seed, replicate count, and algorithm.

## Confidence intervals
Check ordered bounds, reproducibility, valid confidence-level checks, and handling of insufficient successful fits.

## HYFRAN comparison protocol
Record exact AMS values, imported count, active count, excluded observations, selected HYFRAN estimator, parameter values, return periods, quantiles, confidence level, and uncertainty method if known.
Compare in order: active sample size; mean/std; parameters; quantiles; then uncertainty.
Do not assume HYFRAN's confidence intervals use the same method as Hydro-Freq's bootstrap intervals.
