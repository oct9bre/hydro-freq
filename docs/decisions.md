# Hydro-Freq decisions — verified conventions and differences

> Generated from `src/hydro_freq/decisions.py`. Do not edit by hand;
> edit the module and run `python3 -m hydro_freq.decisions --sync`.

This is the single source of truth for what was verified against the
HYFRAN screenshots, what is a deliberate difference, and what is simply a
convention. The user-supplied HYFRAN screenshots were the primary evidence
but are not redistributed. Convenience JSON/CSV files accompanying them
were hardcoded approximations and were not used as references.

## Decision table

| Topic | Status | Hydro-Freq | HYFRAN / alternative | Evidence |
|---|---|---|---|---|
| AMS sample | Convention | 69 annual maxima; final nine repeat earlier values; no rows dropped | HYFRAN input: same 69 values; estimator not recorded | `examples/hyfran_reference.json` |
| GEV MLE parameters | Matched | loc=43.8002, scale=14.5090, xi=+0.255857 | HYFRAN: u=43.8002, alpha=14.509, k=-0.255857 | `tests/test_hyfran_screenshots.py` |
| GEV MLE quantiles | Matched | T=10: 87.9 mm; T=50: 141.0 mm; T=100: 171.0 mm | HYFRAN: 87.9 / 141.0 / 171.0 mm (three significant figures) | `examples/hyfran_reference.json` |
| GEV shape sign | Convention | xi; xi=0 reduces exactly to Gumbel | HYFRAN prints k=-xi; scipy.stats.genextreme uses c=-xi | `tests/test_distributions_gev.py` |
| Parameter names | Convention | loc and scale everywhere, including JSON and reports | HYFRAN labels the same quantities u and alpha | `docs/concepts.md section 10` |
| Gumbel MoM (the default) | Matched | loc=45.3914, scale=19.0869; T=100 = 133.19 mm | HYFRAN screenshot: u=45.3914, alpha=19.0869; X100=133 mm | `tests/test_hyfran_screenshots.py` |
| Gumbel MLE | Deliberate difference | loc=45.9299, scale=16.5729; T=100 = 122.17 mm; logL=-306.3638 | HYFRAN prints u=45.8308, alpha=16.7675; X100=123 mm; logL=-306.3741 | `tests/test_hyfran_screenshots.py` |
| GEV MoM | Deliberate difference | population variance (ddof=0) and biased skewness | HYFRAN uses sample variance (ddof=1) and bias-corrected skewness | `tests/test_hyfran_screenshots.py` |
| Chi-square statistic and bins | Matched | X2=3.3188; 10 equal-probability bins; df=6 | HYFRAN: X2=3.32; 10 classes; ddl=6 | `tests/test_hyfran_screenshots.py` |
| Goodness-of-fit p-values | Deliberate difference | bootstrap-calibrated; parameters refit from each simulated sample | HYFRAN reports asymptotic chi-square p=0.7679 | `docs/concepts.md section 5` |
| Bootstrap quantile intervals | Not verified | percentile intervals from our own parametric bootstrap | HYFRAN uncertainty settings not recorded in the supplied result | `examples/hyfran_reference.json` |
| Return-period convention | Convention | q = 1 - 1/T; quantile x(q) = loc - scale * ln(-ln(q)) for Gumbel | Common shorthand: '100-year flood' means 1% exceedance per year | `docs/spec.md` |
| Estimator choice | Convention | explicit -e; Gumbel defaults to MoM; AIC/BIC only for MLE fits | No estimator was recorded in the HYFRAN result | `README.md` |
| Model selection | Convention | `select` ranks all families but never picks a winner | With several -T values, comparison is at the longest period only | `README.md` |
| Reproducibility | Convention | explicit seed/replicates/workers; SHA-256 fingerprint; project replay | Combining --project with another analysis option is an error | `tests/test_project.py` |
| GEV shape bound | Convention | xi bounded to (-0.9, 2.0) for numerical stability | Unbounded optimisation is unstable for short samples | `docs/spec.md` |

## Detail

- **AMS sample** (Convention): The user confirmed all 69 rows are genuine, including the repeated tail. Silent exclusion would change the fit, so none is allowed.
- **GEV MLE parameters** (Matched): Values were transcribed from the HYFRAN result screenshots, not from the hardcoded _Numeric approximations. Agreement is to printed precision.
- **GEV MLE quantiles** (Matched): All twelve screenshot quantiles agree within the tolerance implied by HYFRAN's printed precision (0.5 mm here).
- **GEV shape sign** (Convention): One sign conversion is applied at the boundary. The engine never mixes the two notations; reports always use xi.
- **Parameter names** (Convention): Same numbers, different names. Aliases u and alpha resolve in `hydro-freq explain`.
- **Gumbel MoM (the default)** (Matched): Gumbel defaults to MoM here. The sample standard deviation uses ddof=1, as required by the Gumbel MoM equations.
- **Gumbel MLE** (Deliberate difference): Our solution satisfies the score equations exactly and has the higher likelihood. The '122 mm' figure in the cheat sheet is this MLE fit, not the default MoM fit (133 mm).
- **GEV MoM** (Deliberate difference): Reproducing HYFRAN's moment convention in a test matches its screenshot parameters exactly; our published MoM numbers are deliberately not changed to pretend compatibility.
- **Chi-square statistic and bins** (Matched): Inner bin edges are fitted quantiles F^-1(j/k), so each bin expects n/k values. The statistic matches to the printed precision.
- **Goodness-of-fit p-values** (Deliberate difference): Textbook tables are too optimistic after fitting to the same sample. Our p-value depends on explicit -n and -s; fast `select` shows '—' rather than an unearned number.
- **Bootstrap quantile intervals** (Not verified): Intervals are reproducible (seed, replicate count, confidence level) but are not claimed to be HYFRAN intervals.
- **Return-period convention** (Convention): A return period is an average waiting time, not a schedule. Hydrological judgement still decides which periods matter.
- **Estimator choice** (Convention): The CLI never switches estimators silently, and information criteria are omitted when the fit did not maximise likelihood.
- **Model selection** (Convention): Use `analyze ... -T ...` to see every requested period side by side. Fast mode has p-values off by default; -n opts into calibration.
- **Reproducibility** (Convention): -w changes speed only: with the same seed the numbers are bit-identical for every worker count. Settings cannot be silently overridden.
- **GEV shape bound** (Convention): The bound is stated in reports and docs rather than applied invisibly.

## Reading the statuses

- **Matched** — agrees with the screenshot to printed precision.
- **Deliberate difference** — a different, documented convention or a
  better solution; not claimed to be compatible.
- **Convention** — a choice made explicitly and stated in reports.
- **Not verified** — no reliable reference was supplied; do not claim
  agreement.
