# Hydro-Freq conventions and distribution details

The exact rules live in [spec.md](spec.md); what was verified and where we
deliberately differ live in [decisions.md](decisions.md). This page collects
the mathematical conventions and estimator formulas for all eight families.
## Conventions and mathematical decisions

* Distribution: `F(x) = exp(-exp(-(x - loc) / scale))`,
  `x(q) = loc - scale * ln(-ln(q))`, `scale > 0`, matching
  `scipy.stats.gumbel_r`. In code the parameters are `loc` and `scale`;
  HYFRAN may label the same quantities `u` and `alpha`.
* Return period: `T = 1 / (1 - q)`, so `q = 1 - 1/T` for `T > 1`; reduced
  variate `y = -ln(-ln(q))` and quantile `x_T = loc + scale * y`. Tables are
  sorted by increasing `T`. The default list `2, 5, 10, 20, 50, 100` is a
  convenience, **not** HYFRAN's default. No intermediate values are rounded.
  Return periods so large that `q = 1 - 1/T` rounds to `1.0` in float64 are
  rejected explicitly. Extremal reduced variates use the stable
  `-log1p(-1/T)` form, and non-finite reduced variates or quantiles raise
  rather than being reported.
* MoM uses the sample standard deviation with **`ddof=1`**:
  `scale = s * sqrt(6) / pi`, `loc = mean - gamma * scale`, with
  `gamma = 0.5772156649015329`. Using population moments (`ddof=0`) is a
  different convention and is never mixed in.
* MLE minimises the negative log-likelihood over `(loc, log(scale))` with BFGS
  and an analytic gradient; convergence information is returned and optimiser
  failure raises rather than falling back to another estimator. It is
  cross-checked against `scipy.stats.gumbel_r.fit`.
* PWM/L-moments uses ascending order statistics with zero-based index `j`:
  `b0 = mean(x)`, `b1 = mean((j / (n - 1)) * x_sorted[j])`,
  `scale = (2*b1 - b0) / ln(2)`, `loc = b0 - gamma * scale`.
* Plotting positions: Weibull `i/(n+1)`, Hazen `(i-0.5)/n`,
  Cunnane `(i-0.4)/(n+0.2)`, Gringorten `(i-0.44)/(n+0.12)`. Ranked
  observations are sorted ascending; tied observations share their average
  rank (for example ranks 1 and 2 both become 1.5) and therefore share the
  same plotting position and return period. These empirical probabilities are
  not fitted probabilities.
* Goodness-of-fit: KS `D`, Anderson-Darling `A²` and Pearson's chi-square `X²`
  are computed against the fitted CDF. Because parameters come from the same
  sample, naive one-sample p-values are **not** calibrated; all p-values use a
  parametric bootstrap that simulates from the fitted distribution at the
  observed sample size, refits with the same estimator, and recomputes the
  statistic: `p = (1 + #replicates >= observed) / (1 + successful)`. Chi-square
  uses explicit equal-probability bins (see below). The three statistics are
  evaluated independently: when chi-square bins are unavailable (for example on
  a short sample), KS and Anderson-Darling still return their calibrated
  results and the chi-square fields stay missing rather than failing the whole
  report.
* Uncertainty: bootstrap **percentile** intervals for return-period quantiles.
  Confidence level, replicate count, and integer seed are explicit; successful,
  failed, and skipped replicate counts are reported. `n_failed` counts
  attempted replicates whose refit or statistic failed; `n_skipped` counts
  replicates not attempted because an early stop showed that the 90% minimum
  success rate could no longer be reached, so
  `n_successful + n_failed + n_skipped == n_bootstrap`. At least 100
  replicates are required and at least 90% of fits must succeed, otherwise the
  analysis fails clearly. These are not claimed to be HYFRAN intervals.
* Information criteria: AIC `= 2k - 2*loglik`, BIC `= k*ln(n) - 2*loglik`,
  `k = 2`, are reported only for MLE. For MoM/PWM the likelihood is labelled
  `log_likelihood_at_estimate` and AIC/BIC are omitted, because those estimates
  do not maximise likelihood.

## GEV conventions (v2)

* Maximum form: `F(x) = exp(-(1 + xi*(x-loc)/scale)^(-1/xi))` where
  `1 + xi*(x-loc)/scale > 0`; `loc`/`scale`/`shape` are `mu`/`sigma`/`xi`.
  At `xi = 0` GEV reduces exactly to the v1 Gumbel distribution.
* **SciPy's `genextreme` shape is `c = -xi`**; all cross-checks convert the
  sign. At `c = 0`, `genextreme` is the same as `gumbel_r` with the same
  `loc` and `scale`.
* Reduced variate: `y_T = ((-ln q)^(-xi) - 1) / xi` (Gumbel limit
  `-ln(-ln q)`); quantile `x_T = loc + scale * y_T`.
* MoM matches mean, variance and skewness using `ddof=0` moments and solves
  the shape from the theoretical skewness (bracketed root-finding). This is a
  different convention from Gumbel MoM's mandatory `ddof=1`.
* MLE optimises `(loc, log(scale), xi)` with Nelder-Mead under the feasibility
  constraint, with shape bounded to `(-0.9, 2.0)`. The primary starting value
  comes from PWM; if PWM cannot be formed or its optimiser run fails,
  deterministic feasible fallback starts are tried and the best valid result is
  returned. Every accepted result must be finite, strictly inside the shape
  bounds, supported by the sample, and have a finite log-likelihood; otherwise
  failure raises.
* PWM uses the first three L-moments: `b0`, `b1`,
  `b2 = mean(j(j-1)/((n-1)(n-2)) * x_sorted[j])`, then solves
  `tau3 = (2*3^xi - 3*2^xi + 1)/(2^xi - 1) = L3/L2`.
* Information criteria use `k = 3` for GEV. For non-MLE fits the likelihood is
  still labelled `log_likelihood_at_estimate`.

## Other distributions (v3)

* All fits report `loc`, `scale`, `shape`, `family`, `method`, `sample_size` and
  `n_parameters` (2 for Normal/Log-Normal/Gamma, 3 for GEV).
* Quantiles, simulation and fitted probabilities dispatch on `family`; the
  reduced-variate column is always `(quantile - loc) / scale`.
* **Normal**: MoM uses `ddof=1`, MLE uses `ddof=0` (matching `scipy.norm.fit`),
  PWM uses `lambda2 = sigma / sqrt(pi)`.
* **Log-Normal**: fitted in log-space; `loc = 0` (threshold), `scale = exp(mu)`,
  `shape = s` (log-space sd). Zero and negative observations are rejected.
* **Gamma**: `loc = 0`, `shape = a > 0`, `scale = theta > 0`. MoM uses
  `a = mean^2 / variance`, MLE optimises `(log a, log theta)` with a convergence
  check, PWM uses `lambda2 = theta * Gamma(a+0.5) / (Gamma(a) * sqrt(pi))`.
  Gamma shape is bounded to `(1e-3, 1e4)` for stability. Zero and negative
  observations are rejected.
* All three estimators are available for every family. Comparisons never pick a
  distribution for you, and p-values/confidence intervals keep their explicit
  seeds and settings.

## Additional distributions (v7)

* **Pearson III**: `shape = gamma` is the population skewness (SciPy's convention
  is confirmed). Verified relations: `tau3 = gamma / 6` and
  `lambda2 / sigma = Gamma(alpha + 0.5) / (Gamma(alpha) * sqrt(pi * alpha))`
  with `alpha = 4 / gamma**2`. `gamma = 0` is the Normal limit. Pearson III
  MLE keeps the documented **interior** convention `|gamma| < 2`: it requires a
  successful optimiser run, a finite likelihood strictly improving on the MoM
  start, and a sample inside the support, and its failure reason (including
  reaching the `|gamma| = 2` boundary, where no interior maximum exists) is
  surfaced in comparison, selection, report, and CLI error metadata.
* **Log-Pearson III**: base-10 convention. `Y = log10(X)` follows Pearson III;
  fitted `loc`, `scale`, `shape` are the log-space mean, standard deviation and
  skewness. Quantiles are `10**Y`. Zero/negative observations are rejected.
  Every estimator result is validated for finite parameters, skew within
  `|gamma| <= 10`, and a finite log-likelihood before it is accepted.
* **Log-Normal 3P**: free threshold `loc = tau`, `scale = exp(mu)`,
  `shape = sigma`; requires values strictly above the threshold. MoM, MLE and
  PWM use verified shifted-lognormal moment/L-moment relations. MLE starts from
  the MoM fit when available; if MoM cannot be formed or its optimiser run
  fails, deterministic shifted-log fallback starts are tried and the best valid
  converged result is returned. Accepted results require finite parameters,
  `0 < sigma < 5`, `tau < min(x)`, and a finite log-likelihood.
* All MoM/PWM/MLE estimators validate finite parameters and support after
  fitting; overflow in moments becomes an explicit `ValueError` or
  `RuntimeError`, never a fit with `NaN` or infinite parameters.
* Quantile and reduced-variate computation dispatch by family, so log families
  use log-space z-scores instead of `(quantile - loc) / scale`.
* `compare`, `select`, `plot` and CLI choices extend automatically via the
  distribution registry. `select` is fast by default (no bootstrap); calibrated
  GOF p-values are opt-in with `-n`, and `-w` parallelises that path.

### Chi-square binning and p-value (v8)

* Bins are **equal-probability**: the inner edges are the fitted quantiles
  `F⁻¹(j/k)` for `j = 1 … k−1`, so every bin has expected count `n/k` under the
  fitted model. A value exactly on an edge goes into the bin to its right.
* Default `k = 10`, reduced only when the sample is too small (`k ≤ n−1`) or
  would leave fewer than one degree of freedom. Pass `--n-bins` (or `n_bins=`
  in Python/projects) to set `k` explicitly; invalid values are rejected, never
  silently adjusted. Stored in a project only when explicit, so older project
  fingerprints are unchanged.
* Degrees of freedom are `df = k − 1 − n_parameters` and are reported with the
  statistic. The **p-value is bootstrap-calibrated**, not the asymptotic
  `chi2.sf` value; bins are rebuilt from each refit. A `low_expected_count`
  flag is set when `n/k < 5` (common in short AMS), where the asymptotic
  approximation would be unreliable. Very short records (at most
  `n_parameters + 2` observations) cannot form a valid chi-square test; in
  `goodness_of_fit` and selection that statistic is omitted with KS/AD still
  reported, while a direct chi-square request fails with an explicit message.
