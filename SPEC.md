# Hydro-Freq v1 — Specification

## 1. Purpose
Perform flood-frequency analysis of an Annual Maximum Series (AMS) using the Gumbel / EV1 distribution. Estimate parameters, calculate return-period quantiles, provide empirical plotting positions, goodness-of-fit diagnostics, quantile uncertainty, and a minimal CLI.

## 2. Input
Accept a one-dimensional sequence of finite numeric observations.
- Require at least 3 observations for fitting.
- Reject empty, non-numeric, NaN, infinity, and non-1D inputs with clear errors.
- Never silently remove invalid values.
- CSV loading must require a value column unless there is exactly one numeric column.
- Optional metadata: series name, units, period, source.
- If an explicit active/inclusion column exists, distinguish imported count from active count. Never infer exclusions.

## 3. Gumbel maximum-value distribution
Parameters:
- `loc`: location (HYFRAN may call this `u`);
- `scale`: scale, strictly positive (HYFRAN may call this `alpha`).

CDF:
F(x) = exp(-exp(-(x - loc) / scale))

Exceedance probability:
P(X > x) = 1 - F(x)

Quantile:
x(q) = loc - scale * ln(-ln(q)), for 0 < q < 1.

Return period:
T = 1 / (1 - q), hence q = 1 - 1/T for T > 1.

Functions should support scalar and array inputs where sensible, preserve array shape, and validate domains.

## 4. Parameter estimation

Implement three separate estimators.

### 4.1 Method of Moments (MoM)
Use sample mean and sample standard deviation:
- mean = sum(x) / n
- s = sqrt(sum((x - mean)^2) / (n - 1)) (`ddof=1`)
- Euler-Mascheroni constant gamma = 0.5772156649015329
- scale = s * sqrt(6) / pi
- loc = mean - gamma * scale

This `ddof=1` convention is mandatory for the named MoM estimator. Some references use population moments (`ddof=0`); do not mix conventions.

### 4.2 Maximum Likelihood (MLE)
Estimate `loc` and positive `scale` by minimising negative Gumbel log-likelihood. Optimise `(loc, log_scale)` and set `scale = exp(log_scale)`. Check optimiser success and return convergence information. Do not silently fall back to another estimator. Cross-check with `scipy.stats.gumbel_r.fit`.

### 4.3 Probability Weighted Moments (PWM) / L-moments
For ascending order statistics x_(1) ... x_(n), using zero-based index j:
- b0 = mean(x)
- b1 = (1/n) * sum((j/(n-1)) * x_sorted[j]), j = 0 ... n-1
- scale = (2*b1 - b0) / ln(2)
- loc = b0 - gamma * scale

This is the Gumbel PWM estimator expressed through the first two L-moments. Validate scale > 0.

## 5. Return-period table
For each supplied return period T:
- require finite T > 1;
- q = 1 - 1/T;
- reduced variate y = -ln(-ln(q));
- x_T = loc + scale*y.
Return columns: `return_period_years`, `non_exceedance_probability`, `reduced_variate`, `quantile`.
Support user-supplied return periods. A default list may be provided but must be labelled as a convenience, not HYFRAN's default.
Quantiles must be non-decreasing as T increases.

## 6. Empirical plotting positions
Sort observations ascending and use ranks i = 1 ... n. Support:
- Weibull: i/(n+1)
- Hazen: (i-0.5)/n
- Cunnane: (i-0.4)/(n+0.2)
- Gringorten: (i-0.44)/(n+0.12)
Return rank, observed value, non-exceedance probability, and empirical return period 1/(1-q). Do not confuse empirical positions with fitted probabilities.

## 7. Goodness-of-fit
Implement:
- Kolmogorov-Smirnov statistic D;
- Anderson-Darling statistic for fitted Gumbel.

Because parameters are estimated from the same sample, ordinary one-sample KS/AD p-values are not generally calibrated. Provide approximate parametric-bootstrap p-values: simulate from fitted Gumbel, refit the same estimator to each replicate, and recompute the statistic. Replicate count and random seed must be explicit. Report bootstrap settings. Do not present naive `scipy.stats.kstest` p-values as calibrated for fitted parameters.

Chi-square was not required in v1; v8 added it as an extension with explicit
equal-probability bins, reported degrees of freedom and the same
parametric-bootstrap p-value method described above.

## 8. Quantile uncertainty
Use parametric-bootstrap percentile confidence intervals:
1. Fit selected estimator to observed AMS.
2. Simulate same-size samples from fitted Gumbel.
3. Refit the same estimator to each sample.
4. Calculate requested return-period quantiles.
5. Calculate percentile bounds at requested confidence level.

Make confidence level, replicate count, and random seed explicit. Report successful/failed replicates. Fail clearly if too few fits succeed. Label these as bootstrap percentile intervals, not HYFRAN intervals unless verified.

## 9. Information criteria
For MLE, report maximised log-likelihood, AIC = 2k - 2 loglik, BIC = k ln(n) - 2 loglik, k=2.
For MoM/PWM, do not imply parameters maximise likelihood. If reporting likelihood at those estimates, label it `log_likelihood_at_estimate`; explain the distinction.

## 10. Output and CLI
Report dataset name/count/units, estimator, `loc`, `scale`, return-period table, and optional diagnostics/intervals with settings and warnings.
Provide JSON output that is valid JSON with no progress text on stdout.
Minimal CLI: read CSV, select value column, choose estimator (`mom`, `mle`, `pwm`), accept return periods, output text or JSON.

## 11. Non-goals
No GEV or other distributions, automatic distribution selection, GIS, mapping, hydraulic simulation, database, GUI, TUI, web/cloud service, HYFRAN project-file import, or claims of matching HYFRAN confidence intervals without identifying its method.
