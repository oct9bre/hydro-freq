# Hydro-Freq

Small, readable Python library and minimal CLI for flood-frequency analysis of an
Annual Maximum Series (AMS). Supported distributions: **Gumbel (EV1)**, **GEV**,
**Normal**, **Log-Normal** and **Gamma**. There is an explicit comparison table,
but no automatic distribution selection, GUI/TUI, GIS, database, or web service.
A desktop application is a possible future direction, not part of this engine.

Version 1 was Gumbel-only; v2 added GEV (`xi = 0` exactly matches Gumbel); v3
added Normal, Log-Normal and Gamma; v7 added Pearson III, base-10 Log-Pearson
III and three-parameter Log-Normal; v8 added chi-square goodness-of-fit.
All three estimators (MLE, MoM, L-moments) are available for every family.
All v1 behaviour and the `gumbel` CLI default are preserved.

Production calculations live in importable modules under `src/hydro_freq/`.
Released under the [MIT license](LICENSE); see [NOTICE.md](NOTICE.md) for how
the HYFRAN reference material and the sample data are handled.

**What was actually verified?** `docs/decisions.md` is the canonical table of
conventions, HYFRAN matches and deliberate differences. It and the cheat-sheet
section are generated from `src/hydro_freq/decisions.py`; ask the CLI with
`hydro-freq explain decisions` (or `explain hyfran` for the HYFRAN rows only).

Numbers shared by the prose docs live in `src/hydro_freq/canonical.py`; run
`python3 -m hydro_freq.canonical --sync` after changing them, and `--check`
verifies the generated blocks are current. Text outside the marked blocks is
never rewritten.

**New here? Start with the [notebook tutorial](notebooks/README.md)** —
`00_quickstart.ipynb` gets you to a 100-year flood estimate in five minutes, and
the series goes on to cover every use case. Prefer text? Try
[`docs/tutorial.md`](docs/tutorial.md) for a hands-on walkthrough, or
[`docs/concepts.md`](docs/concepts.md) for the plain-language theory.
All guides are indexed in [`docs/README.md`](docs/README.md). To help develop
the project, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Instant explanations

Ask the CLI about a concept while you are reading a report:

```bash
hydro-freq explain p-value
hydro-freq explain return period          # aliases work: T, u, alpha, k, L-moments
hydro-freq explain chi-square -j          # clean JSON for scripts
hydro-freq explain decisions              # full verified-decisions table
hydro-freq explain --list                 # all 30 terms and aliases
```

`explain` is pure Python and loads no NumPy, Pandas, SciPy or Matplotlib, so it
answers in about 0.08 s (other commands still pay the normal import cost).
Unknown terms get a suggestion, never an automatic correction. It is the short
answer; `docs/concepts.md` and the notebooks remain the long answer.

## Installation / running

Requires **Python 3.10+**. `pip` installs the runtime libraries (NumPy, SciPy,
Pandas, Matplotlib) automatically from `pyproject.toml` — you do not install
them by hand. There is no PyPI release yet.

### 1. Install from GitHub (recommended)

```bash
git clone https://github.com/oct9bre/hydro-freq.git
cd hydro-freq
python3 -m pip install -e .
hydro-freq --help
```

`-e` means editable: keep the folder if you want to change the code. To run the
tests too:

```bash
python3 -m pip install -e '.[dev]'
python3 -m pytest
```

Quote `.[dev]` in zsh — unquoted, the shell treats it as a glob and fails.

### 2. Optional virtual environment

For isolation on a fresh machine, create one before installing:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Two commands are installed: `hydro-freq` and `hydro-freq-compare`.

## Python API

```python
import numpy as np
from hydro_freq.estimation.gumbel import method_of_moments
from hydro_freq.analysis import return_period_table

ams = np.array([120.0, 145.0, 132.0, 167.0, 151.0])
fit = method_of_moments(ams)
table = return_period_table(fit, [2, 5, 10, 20, 50, 100])
print(table)
```

Available modules:

| Module | Purpose |
|---|---|
| `data.py` | AMS validation, CSV loading, explicit active/inclusion columns |
| `constants.py` | Shared Euler-Mascheroni constant `EULER_GAMMA` |
| `distributions/base.py` | Shared validators and the Gumbel core formulas used at `xi = 0` |
| `distributions/gumbel.py` | Pure `cdf`, `sf`, `ppf`, `isf` (no fitting or I/O) |
| `distributions/gev.py` | Pure GEV `cdf`, `sf`, `ppf`, `isf`; `shape=0` delegates to Gumbel |
| `distributions/normal.py` | Pure Normal `cdf`, `sf`, `ppf`, `isf` |
| `distributions/lognormal.py` | Pure Log-Normal functions (`loc=0`, `scale=exp(mu)`, `shape=s`) |
| `distributions/gamma.py` | Pure Gamma functions (`loc=0`, `shape=a`, `scale=theta`) |
| `distributions/pearson3.py` | Pure Pearson III functions (`shape = gamma` skewness) |
| `distributions/logpearson3.py` | Pure base-10 Log-Pearson III functions |
| `distributions/lognormal3.py` | Pure three-parameter Log-Normal functions (free threshold) |
| `estimation/gumbel.py` | Gumbel MoM/MLE/PWM and `fit_gumbel` |
| `estimation/gev.py` | GEV MoM/MLE/PWM and `fit_gev` |
| `estimation/normal.py` | Normal MoM/MLE/PWM and `fit_normal` |
| `estimation/lognormal.py` | Log-Normal MoM/MLE/PWM in log-space and `fit_lognormal` |
| `estimation/gamma.py` | Gamma MoM/MLE/PWM and `fit_gamma` |
| `estimation/pearson3.py` | Pearson III MoM/MLE/PWM and `fit_pearson3` |
| `estimation/logpearson3.py` | Log-Pearson III MoM/MLE/PWM in base-10 log space |
| `estimation/lognormal3.py` | Three-parameter Log-Normal MoM/MLE/PWM |
| `comparison.py` | Fit every family with the same estimator and compare likelihood/AIC/BIC/KS/AD/chi-square |
| `selection.py` | Guided model-selection evidence (ΔAIC, bootstrap GOF, tail notes); never auto-selects |
| `plots.py` | Frequency curves, return-period plots, comparison overlay and Q-Q plot (matplotlib) |
| `project.py` | Year-aware datasets, analysis configs, versioned JSON projects, fingerprints |
| `compare.py` | Structured comparison with a recorded reference (e.g. HYFRAN) |
| `analysis.py` | Return-period tables, fitted observed-value probabilities |
| `plotting_positions.py` | Weibull, Hazen, Cunnane, Gringorten empirical positions |
| `diagnostics.py` | KS `D`, Anderson-Darling `A²`, chi-square `X²`, bootstrap-calibrated p-values |
| `uncertainty.py` | Parametric-bootstrap percentile confidence intervals |
| `report.py` | Report assembly and JSON-safe output; no statistical formulas |
| `cli.py` | CSV input, estimator and return-period selection, text/JSON output |
| `explanations.py` | Short plain-language term explanations for `hydro-freq explain` (pure stdlib) |
| `decisions.py` | Canonical conventions/verification table; generates `docs/decisions.md` and the cheat-sheet section |
| `canonical.py` | Shared verified numbers; regenerates marked facts blocks in the docs with `--sync` |

### Reproducible projects (Python)

```python
from hydro_freq.project import (
    AnalysisConfig, HydrologicalDataset, Project, run_project, save_project, load_project
)

dataset = HydrologicalDataset(
    years=[2015, 2016, 2017, 2018, 2019],
    values=[120, 145, 132, 167, 151],
    units="mm",
    name="River A",
    imported_count=5,
    active_count=5,
)
config = AnalysisConfig(family="gumbel", estimator="mle", n_bootstrap=300, random_state=7)
project = Project(dataset=dataset, config=config)
result = run_project(project)       # same engine functions, recorded settings
print(result.fingerprint)           # SHA-256 of data + settings + engine version
save_project(project, "analysis.json")
assert load_project("analysis.json").fingerprint() == result.fingerprint
```

### CSV input rules

* `value_column` is required unless the file has exactly one numeric column;
  boolean columns are never treated as values.
* An `inclusion_column` must be named explicitly; exclusions are never inferred.
  Boolean columns use `True`/`False`, numeric columns accept only `1`/`0`, and
  text columns require both `active_marker` and `inactive_marker`.
* Imported and active counts are reported separately. Blank lines are kept as
  missing rows so no observation is dropped silently; missing, non-finite,
  non-numeric, non-1D, and short (< 3) samples always raise.
* Include a header row. A file whose first line is a number is read by pandas
  as `header=0`, so that number becomes the column name and is not analysed:
  69 lines report `active=68`. There is no "no header" CLI switch; add a header
  such as `flow` instead of relying on inference.

## CLI

The installed command is `hydro-freq`. Use short or long flags:

```bash
hydro-freq data.csv -c flow -e mom -T 2 10 100
hydro-freq analyze data.csv -c flow -e mle --diagnostics --intervals \
    -n 1000 -s 0 --confidence-level 0.95 -j
hydro-freq analyze data.csv -c flow -d gev -e mle -T 5 10 100
hydro-freq compare data.csv -c flow -e mle -j
hydro-freq analyze data.csv -c flow -p results.svg --plot-kind return-period --intervals
```

`analyze` is explicit; the first form (no subcommand) is a compatible alias.

From a checkout without installing, prefix any command with
`PYTHONPATH=src python3 -m hydro_freq.cli` instead of `hydro-freq`.

`--plot` saves a `.png`, `.svg`, `.pdf`, `.jpg` or `.jpeg` file; available
kinds are `frequency`, `return-period`, `comparison` and `qq`. Use `-p -` to
write PNG bytes to stdout instead, with no text report — handy in a kitty
terminal:

```bash
hydro-freq analyze data.csv -c flow -p - --plot-kind frequency | icat -
```

`-p -` cannot be combined with `-j`, `--format` or `--output` (the CLI says so
rather than silently discarding them). Plotting functions in `plots.py` accept
an optional Matplotlib `ax`, never call `show()`, and contain no statistical
formulas.

Reproducible projects:

```bash
hydro-freq analyze data.csv -c flow --year-column year -e mle \
    -S analysis.json -j
hydro-freq project run analysis.json -j
```

`--project` reruns the exact stored dataset and settings; combining it with any
other analysis option is an error rather than a silent override. Every JSON
output includes a SHA-256 `fingerprint` of the data, settings and engine version.

`--distribution` accepts `gumbel`, `gev`, `normal`, `lognormal`, `lognormal3`,
`gamma`, `pearson3`, `logpearson3`.
`--compare` reports all five families fitted with the same estimator; AIC/BIC
are filled only for MLE.

Reference comparison:

```bash
PYTHONPATH=src python3 -m hydro_freq.compare            # text
PYTHONPATH=src python3 -m hydro_freq.compare --json     # structured result
PYTHONPATH=src python3 -m hydro_freq.compare --estimator mom
```

### Unix-style interface

The CLI follows POSIX conventions. Long flags above still work; short aliases
are available:

| Short | Long |
|---|---|
| `-c` | `--value-column` |
| `-d` | `--distribution` |
| `-e` | `--estimator` |
| `-T` | `--return-periods` |
| `-n` | `--bootstrap` |
| `-s` | `--seed` |
| `-w` | `--workers` |
| `-p` | `--plot` |
| `-o` | `--output` |
| `-j` | `--json` |
| `-q` | `--quiet` |
| `-P` | `--project` |
| `-S` | `--save-project` |
| `-V` | `--verbose` |

Optional git-style subcommands are also available; the original single-command
form remains a valid alias for `analyze`:

```bash
hydro-freq analyze data.csv -c flow -d gev -e mle -T 10 100 -j
hydro-freq compare data.csv -c flow -e mle -j
hydro-freq select data.csv -c flow -e mle -T 10 50 100 -j                 # fast
hydro-freq select data.csv -c flow -e mle -T 10 50 100 -n 1000 -s 0 -w 4 -j  # calibrated
hydro-freq hyfran -j
hydro-freq project show analysis.json -j
hydro-freq project run analysis.json -j
hydro-freq plot data.csv -c flow -p out.svg --plot-kind qq
hydro-freq explain p-value                 # instant, no SciPy import
hydro-freq explain --list -j               # machine-readable term index
```

```bash
hydro-freq --version
hydro-freq --print-completion bash >> ~/.bash_completion
echo 'flow;12;15;18' | tr ';' '\n' | hydro-freq analyze - -c flow -j
```

Conventions:

- stdout carries data only; stderr carries diagnostics.
- exit `0` = success, `1` = data/runtime error, `2` = usage error.
- Usage mistakes (a stray `-`, `-r` instead of `-e`, a misspelled command)
  produce one short error line plus a `--help` hint on stderr — no usage dump
  and no traceback. Suggestions never silently change what you typed. Set
  `HYDRO_FREQ_DEBUG=1` to see a full traceback for unexpected internal errors.
- `-` as the CSV path reads stdin; `--` ends option parsing.
- `-o FILE` writes the report/JSON to a file; `-q` suppresses stdout.
- `-f/--format {text,json,csv}` (`csv` emits only the return-period table).
- Colour is off by default, `auto` only on a TTY, honours `NO_COLOR`, and never
  appears in JSON. Use `--color always|never` to override.
- `--explain` adds plain-language notes to text output.
- Text output defaults to a short, polished summary with the full fingerprint
  and all caveats. `-V` / `--verbose` prints the complete technical report
  (reduced variate, full precision, likelihood label, all warnings). JSON and
  CSV output are unchanged. `select` follows the same polished/verbose split.
  Both polished views end with a `LEARN MORE` block of `hydro-freq explain`
  commands matched to the caveats actually shown; JSON/CSV gain no extra field.
- `select` is fast by default: it reports ΔAIC/ΔBIC and raw KS/AD/chi-square
  statistics, with `p = —` and `Bootstrap: off (p-values not calibrated)`. Add
  `-n 100` (or more) for bootstrap p-values — that takes seconds to minutes.
  `-w N` spreads that bootstrap across N CPU workers (default 1); it changes
  only speed, never results, and `-j` still means JSON.
- `select` compares every family at the **longest** requested return period
  only. With `-T 5 10 30 50`, all four periods are recorded in the settings,
  but the evidence table and the reported quantile use T = 50 years. Use
  `analyze -T 5 10 30 50` when you need quantiles at every requested period.

`-h/--help` lists all options and examples.

## Conventions and mathematical decisions

* Distribution: `F(x) = exp(-exp(-(x - loc) / scale))`,
  `x(q) = loc - scale * ln(-ln(q))`, `scale > 0`, matching
  `scipy.stats.gumbel_r`. In code the parameters are `loc` and `scale`;
  HYFRAN may label the same quantities `u` and `alpha`.
* Return period: `T = 1 / (1 - q)`, so `q = 1 - 1/T` for `T > 1`; reduced
  variate `y = -ln(-ln(q))` and quantile `x_T = loc + scale * y`. Tables are
  sorted by increasing `T`. The default list `2, 5, 10, 20, 50, 100` is a
  convenience, **not** HYFRAN's default. No intermediate values are rounded.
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
  Cunnane `(i-0.4)/(n+0.2)`, Gringorten `(i-0.44)/(n+0.12)`. These empirical
  probabilities are not fitted probabilities.
* Goodness-of-fit: KS `D`, Anderson-Darling `A²` and Pearson's chi-square `X²`
  are computed against the fitted CDF. Because parameters come from the same
  sample, naive one-sample p-values are **not** calibrated; all p-values use a
  parametric bootstrap that simulates from the fitted distribution at the
  observed sample size, refits with the same estimator, and recomputes the
  statistic: `p = (1 + #replicates >= observed) / (1 + successful)`. Chi-square
  uses explicit equal-probability bins (see below).
* Uncertainty: bootstrap **percentile** intervals for return-period quantiles.
  Confidence level, replicate count, and integer seed are explicit; successful
  and failed replicate counts are reported. At least 100 replicates are
  required and at least 90% of fits must succeed, otherwise the analysis fails
  clearly. These are not claimed to be HYFRAN intervals.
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
  constraint, with shape bounded to `(-0.9, 2.0)`; failure raises.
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
  with `alpha = 4 / gamma**2`. `gamma = 0` is the Normal limit.
* **Log-Pearson III**: base-10 convention. `Y = log10(X)` follows Pearson III;
  fitted `loc`, `scale`, `shape` are the log-space mean, standard deviation and
  skewness. Quantiles are `10**Y`. Zero/negative observations are rejected.
* **Log-Normal 3P**: free threshold `loc = tau`, `scale = exp(mu)`,
  `shape = sigma`; requires values strictly above the threshold. MoM, MLE and
  PWM use verified shifted-lognormal moment/L-moment relations.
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
  `n_parameters + 2` observations) cannot form a valid chi-square test and fail
  with an explicit message.

## Choosing a distribution

Use `hydro-freq select …` for a **guided report**, not an automatic decision. It
compares all families fitted by the same estimator, reports ΔAIC/ΔBIC,
bootstrap-calibrated KS/AD/chi-square p-values, the GEV shape and long-return
quantiles,
and prints explicit caveats (ΔAIC < 2 ≈ tied; AD emphasises tails; high p ≠
proof; AIC/BIC only comparable under MLE; small-sample warning). The tool never
picks a model for you.

In short: prefer the distribution required by local practice unless the data
clearly supports another; fit all candidates by MLE on the same sample; judge
tail agreement at the return periods you actually design for; prefer the
simpler model when GEV's ξ ≈ 0 or the sample is short.

## HYFRAN compatibility

A recorded reference comparison is available in `examples/hyfran_reference.json`
and `hydro_freq.compare`. For the supplied 69-value precipitation series and
HYFRAN's GEV quantiles (70.3, 87.9, 108, 141, 171, 207, 319 mm for
T = 5…1000 years), **GEV MLE reproduces all seven quantiles to within 0.34 mm** —
within half a unit in the last reported digit. The user-supplied HYFRAN
screenshots were consulted during development but are **not redistributed**;
they confirm the estimator ("Maximum de vraisemblance") and show parameters
`u = 43.8002`, `alpha = 14.509`, `k = -0.255857` (our `xi = -k`),
which our GEV MLE matches to the printed precision. All 12 screenshot quantiles
(T = 1.4286…10000) agree within 0.44 mm. Gumbel MoM and PWM parameters also
match exactly (`u = 45.3914, alpha = 19.0869` and `u = 45.562, alpha = 18.7914`),
and GEV PWM matches within 0.02.

The screenshot "Adequation" tab reports chi-square `X² = 3.32`, 10 classes and
6 degrees of freedom. Our equal-probability bins give `X² = 3.3188` with the
same `k = 10` and `df = 6`, and the asymptotic p-value `chi2.sf(X², 6) = 0.7679`
equals HYFRAN's printed `p = 0.7679`. Hydro-Freq still reports a
bootstrap-calibrated p-value instead, by design.

Two differences are documented rather than silently changed:

* **Gumbel MLE**: HYFRAN prints `u = 45.8308, alpha = 16.7675`; our exact
  score-equation solution is `u = 45.9299, alpha = 16.5729` and has a strictly
  higher log-likelihood. HYFRAN's printed fit is slightly sub-optimal.
* **GEV MoM**: HYFRAN uses sample variance (`ddof=1`) with bias-corrected
  skewness; our named `mom` estimator uses population variance (`ddof=0`) with
  biased skewness. Reproducing HYFRAN's convention gives its printed parameters
  to 0.001, but we keep our documented convention instead of switching
  estimators silently.

The convenience JSON/CSV files that accompanied those screenshots were **not**
verification references: their quantiles were hardcoded approximations (the
Gumbel table was labelled "approximate values"), and they are not redistributed.
Gumbel v1
cannot reproduce the GEV table at all: its `ξ = 0` tail is much lighter (177 mm
vs 319 mm at T = 1000). Compare in the order given in `docs/testing.md`: active
sample size, mean/std, parameters, quantiles, then uncertainty. HYFRAN's
confidence intervals must not be assumed to equal our bootstrap percentile
intervals; its confidence level and method were not supplied.

## Tests

```bash
python3 -m pytest
```

Tests cover validation, every Gumbel and GEV distribution function against SciPy,
all three estimators for both families (with independently verified formulas and
SciPy cross-checks), return periods, plotting positions, statistics and
bootstrap calibration with fixed seeds, confidence intervals, reporting, CLI
text/JSON output, both the recorded HYFRAN comparison and the values read
from the supplied HYFRAN screenshots (`tests/test_hyfran_screenshots.py`), and
execution of all twelve tutorial notebooks (`tests/test_notebooks.py`).
No private coursework dataset is required.

## Limitations

No GUI; no HYFRAN project-file import. GEV shape is bounded to (-0.9, 2.0); Gamma shape to
(1e-3, 1e4); GEV MoM needs sample skewness inside its moment range. GEV and
Gamma MLE use iterative optimisers with explicit convergence checks. Bootstrap
intervals are percentile intervals, not verified HYFRAN intervals. The desktop
application described in the project vision is not implemented.
`examples/gumbel_notebook_example.ipynb` imports package functions rather than
duplicating production calculations.
