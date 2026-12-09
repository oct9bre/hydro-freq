# Hydro-Freq v1 — Implementation Order

Build and test one stage at a time.

0. Inspect repository and `TO-DO.md`; preserve existing files and report proposed changes.
1. Project setup, package skeleton, AMS validation, CSV loading. Test invalid/short inputs and explicit column selection.
2. Gumbel CDF, survival function, quantile, inverse survival. Cross-check against `scipy.stats.gumbel_r`.
3. MoM, MLE, PWM/L-moments as separate estimators. MoM must use `ddof=1`; MLE must check convergence; PWM must follow `SPEC.md`.
4. Return-period table and observed-value probabilities. Test q = 1 - 1/T and monotonic quantiles.
5. Weibull, Hazen, Cunnane, Gringorten plotting positions.
6. KS and AD statistics, then parametric-bootstrap p-values with refitting.
7. Parametric-bootstrap percentile confidence intervals for return-period quantiles.
8. Minimal CLI: CSV input, column, estimator, return periods, text/JSON output. No TUI.
9. README and notebook example that imports package functions rather than duplicating production calculations. Run all tests and CLI smoke test.

## Definition of done
All required stages implemented, automated tests passing, README explains conventions, and remaining HYFRAN differences documented. Do not claim exact compatibility without matching sample selection and calculation conventions.
