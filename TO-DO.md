# Gumbel Model (v1) — Methods, Tests & Build Checklist

A practical checklist for building and verifying the first distribution (**Gumbel / EV1**) in your flood frequency module before adding other distributions or CLI/report polish.

---

## 1. Parameter Estimation Methods

- [x] **Method of Moments (MoM):** Compute sample mean ($\bar{x}$) and sample standard deviation ($s$, `ddof=1`), then calculate scale $\alpha = \frac{\sqrt{6}}{\pi} s$ and location $u = \bar{x} - \gamma \alpha$ ($\gamma \approx 0.5772156649$).
- [x] **Maximum Likelihood Estimation (MLE):** Maximize the Gumbel log-likelihood (minimize negative log-likelihood) over `loc` and `scale` (using log-scale parameterization so `scale > 0`).
- [x] **Probability Weighted Moments (PWM) / L-Moments:** Sort the annual maximum series ascending ($x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}$), compute PWM/L-moment estimators, and solve for Gumbel `loc` and `scale`.

---

## 2. Quantiles & Confidence Intervals

- [x] **Return-period quantile formula ($X_T$):** For return periods $T$, compute non-exceedance probability $q = 1 - \frac{1}{T}$, reduced variate $y_T = -\ln(-\ln(q))$, and quantile $X_T = u + \alpha\, y_T$.
- [x] **Standard error & confidence intervals:** (parametric-bootstrap percentile intervals; settings and success counts reported) Compute standard error and lower/upper confidence bounds for $X_T$ across return periods (via asymptotic/delta-method formulas or parametric bootstrap).

---

## 3. Plotting Positions & Goodness-of-Fit

- [x] **Empirical plotting positions:** Rank observations ascending and compute empirical non-exceedance probabilities using standard formulas (Weibull $\frac{i}{n+1}$, Hazen $\frac{i - 0.5}{n}$, Cunnane $\frac{i - 0.4}{n + 0.2}$, or Gringorten $\frac{i - 0.44}{n + 0.12}$).
- [x] **Kolmogorov-Smirnov (KS) test:** (bootstrap-calibrated p-value, not naive `kstest` p-value) Compare empirical CDF against the fitted Gumbel CDF and report the maximum deviation statistic $D$ and $p$-value.
- [x] **Secondary fit check (Chi-square / Anderson-Darling):** Anderson-Darling statistic with bootstrap-calibrated p-value; chi-square added in v8 with explicit equal-probability bins, reported degrees of freedom and a bootstrap-calibrated p-value.

---

## 4. Selection Criteria & Verification

- [x] **Log-likelihood, AIC, and BIC:** Compute total `loglik`, $\text{AIC} = 2k - 2\,\text{loglik}$, and $\text{BIC} = k\ln(n) - 2\,\text{loglik}$ with $k = 2$ parameters for Gumbel.
- [x] **Cross-check against reference / HYFRAN output:** GEV MLE on the supplied 69-value sample reproduces all seven reference quantiles within 0.34 mm (reported to 3 significant figures). MoM/PWM do not match. Estimator was not explicitly recorded in HYFRAN (MLE inferred, not confirmed), and no shape parameter or uncertainty settings were supplied — see `examples/hyfran_reference.json`, `hydro_freq.compare`, and `README.md`.
- [x] **Unit tests & clean Python/CLI entry point:** Add tests for invalid/short inputs, monotonicity of $X_T$ as $T$ increases, and expose clean Python functions returning dicts/DataFrames plus a CLI wrapper outputting text or JSON.

---

## v1 build status

All checklist items above are implemented. Automated tests cross-check the
Gumbel functions against `scipy.stats.gumbel_r` and the GEV functions against
`scipy.stats.genextreme` (shape `c = -xi`). The HYFRAN comparison was completed
with GEV MLE and agrees to the reported precision; full compatibility is not
claimed because the estimator and uncertainty settings were not recorded.

## GEV v2 status

Added after v1 at the user's request: GEV distribution, three estimators,
distribution-aware analysis/diagnostics/uncertainty/report/CLI, and the
HYFRAN comparison module. Gumbel remains the CLI default and `xi = 0` GEV
matches it exactly.

## v3 status — additional distributions

Added engine support for Normal, Log-Normal and Gamma, each with MoM, MLE and
PWM estimators, SciPy cross-checks, explicit parameter conventions and tests.
The fit contract now carries `family`, `shape` and `n_parameters`; quantiles and
bootstrap simulation dispatch by family. `--compare` reports all five families
with the same estimator. No GUI or project layer was added; the desktop vision
remains a future direction.

## v3b status — plots

Added `plots.py` (frequency curve, return-period curve with bootstrap band,
distribution-comparison overlay, Q-Q plot) and `--plot`/`--plot-kind` CLI flags.
Matplotlib is now an approved runtime dependency. Plot functions only consume
existing engine results; they are headless-safe and do not call `show()`.

## v4 status — reproducible projects

Added `project.py`: year-aware `HydrologicalDataset`, validated `AnalysisConfig`,
versioned `Project` with SHA-256 fingerprint, `run_project()`, JSON save/load,
and CLI `--year-column`, `--save-project`, `--project`. Using `--project` with
other analysis options is an error. All output includes the fingerprint.

## v5 status — Unix-style CLI

Added POSIX conventions: short aliases, optional subcommands (`analyze`,
`compare`, `hyfran`, `project`, `plot`) with the old form kept as an alias,
stdin via `-`, `-o/--output`, `-q/--quiet`, `--format {text,json,csv}`,
`--explain`, `--version`, shell completion, TTY-only colour honouring
`NO_COLOR`, and exit codes 0/1/2. No GUI was added.

## v6 status — guided model selection

Added `selection.py` and `hydro-freq select`: ΔAIC/ΔBIC, bootstrap KS/AD
p-values, GEV shape guidance, long-return quantile comparison and explicit
caveats. The tool never auto-selects a distribution. Docs and tests updated.

## v7 status — additional families

Added Pearson III (shape = population skewness, tau3 = gamma/6), base-10
Log-Pearson III (Pearson III on log10 x) and three-parameter Log-Normal (free
threshold). Each has verified distribution functions and MLE/MoM/L-moment
estimators. Quantiles and reduced variates now dispatch by family so log
families use log-space z-scores. Registry-driven `compare`, `select`, `plot`
and CLI lists extended automatically.

## v8 status — chi-square goodness-of-fit

Added Pearson's chi-square to `diagnostics.py` alongside KS/AD. Bins are
equal-probability with inner edges at fitted quantiles `F^-1(j/k)`, so expected
counts are `n/k`; a value on an edge goes to the bin on its right. Default
`k = 10`, reduced only for short samples or to keep `df >= 1`; an explicit
`--n-bins` / `n_bins` is validated strictly and stored in projects only when
set. Degrees of freedom `k - 1 - n_parameters` are reported, but the p-value is
parametric-bootstrap calibrated (same estimator and seed), not `chi2.sf`.
All three statistics share one set of bootstrap refits. Comparison, selection,
reports and CLI expose the new columns/flags.

## HYFRAN screenshot verification

Added `tests/test_hyfran_screenshots.py` using values transcribed from the
supplied PNGs (not the hardcoded `_Numeric` approximations): GEV MLE parameters
and 12 quantiles match to printed precision; Gumbel MoM/PWM parameters match
exactly; GEV PWM within 0.02; GEV MLE chi-square `3.3188` matches HYFRAN's
`3.32` with the same 10 classes and df = 6. Documented two differences: our
Gumbel MLE is the exact score-equation solution with higher likelihood than
HYFRAN's printed fit, and GEV MoM uses population moments (ddof=0, biased
skewness) while HYFRAN uses ddof=1 with bias-corrected skewness. HYFRAN p-values
are asymptotic; ours are bootstrap-calibrated by design.

## Notebook tutorial series

Added `notebooks/` with ten executed Jupyter notebooks: `00_quickstart` through
`08_hyfran_validation` plus a `09_recipe_book`. Each starts in plain English,
explains every code cell before it runs, recaps what happened, and shows the
equivalent CLI command. Two bundled CSVs need no downloads; every random step
uses an explicit seed. Outputs (tables and figures) are saved in the `.ipynb`
files so the series can be read without a kernel. `tests/notebook_runner.py`
executes notebooks with no nbformat/nbconvert dependency;
`tests/test_notebooks.py` re-runs all twelve and checks for errors. Personal
scratch notebooks in `notebooks/` are allowed and are not executed by the suite.
The two old v1
notebooks in `examples/` are preserved with pointers to the new series.

Added `10_case_study_my_data.ipynb` using the user's `my_data.csv`: 69 values,
GEV MLE matched to the HYFRAN screenshots, 10/30/50/100-year quantiles, KS/AD/
chi-square (3.3188, df=6), 90% bootstrap intervals, comparison/selection evidence
and a saved project. Fixed `my_data.csv`, which had no header: pandas consumed
`93.3` as the column name and analysed only 68 values. Documented the trap in
`01_your_data.ipynb`, the recipe book, `README.md` and `TUTORIAL.md`.

Added a presentation pack: `presentation.md` (15 slides for the locally installed
Go `slides` tool, static outputs plus one `Ctrl+E` live bash block),
`NERD_TUTORIAL.md` (CLI-first companion) and `demo.cast` (asciinema v2 recording
generated from real CLI runs). Deck structure and cast JSON were checked; the
TUI itself needs a real terminal, so full rendering was not possible here.
Added `CHEAT_SHEET.md`: a one-page hydrology-focused summary (numbers to remember,
five commands, expected highlights, ΔAIC ranking, four likely questions and the
headerless-CSV gotcha) for showing the tool to a teacher.

Changed the default text rendering to a polished one-page summary (identity,
observations, family/estimator names, parameters, exceedance-based return-period
table, compact GOF/uncertainty, methodology, all caveats and the full fingerprint).
`-V` / `--verbose` restores the complete technical text; JSON/CSV output is
unchanged. Regenerated `TUTORIAL.md`, `NERD_TUTORIAL.md`, `CHEAT_SHEET.md`,
`presentation.md`, `README.md` and `demo.cast` so saved outputs match.

Applied the same polished-default/verbose split to `hydro-freq select`: a short
ranked evidence table with all caveats and the full fingerprint by default,
`-V` for the full 20-column table. Dataset name and units now flow into
`SelectionResult.settings` so `--units` is visible in text and JSON. Documented
in `README.md` that `select` compares quantiles only at the longest requested
return period.

Made CLI mistakes graceful: a `FriendlyArgumentParser` reports typos in one
concise stderr line with a `--help` hint and exit `2` (no full usage dump),
suggests likely options/commands without auto-correcting them, explains a
stray trailing `-`, and catches unexpected internal errors with a short
message plus `HYDRO_FREQ_DEBUG=1` for the full traceback. `--help` is unchanged.

Fixed `select` performance: Matplotlib is imported lazily only when `-p` is used,
BLAS threads are capped at one per process, and `select` now defaults to a fast
mode (ΔAIC/ΔBIC + raw KS/AD/chi-square statistics, p-values explicitly off).
`-n 100+` opts into bootstrap p-values; `-w/--workers` (default 1) parallelises
only that path and never changes the numbers. Updated README, tutorials,
CONCEPTS and the cheat sheet.

## Instant CLI explanations

Added `hydro-freq explain <term>` with 29 plain-language entries covering the
statistics (AMS, return period, quantiles, `loc`/`scale`/`xi`, estimators, GOF,
AIC/BIC) and CLI settings (`--intervals`, `-s`, `-n`, `-w`, fingerprints,
projects, `select`, HYFRAN). `--list` shows the index, `-j` emits clean JSON,
aliases such as `u`, `alpha`, `k`, `T` and `L-moments` resolve, and unknown terms
get a `did you mean` hint without auto-correction.

To keep it instant, `cli.py` now loads the numerical engine through an
idempotent `_load_engine()` called by `build_parser()`, and `hydro_freq/__init__`
resolves its three public data helpers lazily. Importing `hydro_freq.cli` no
longer imports NumPy, Pandas, SciPy or Matplotlib; `explain` runs in about
0.08 s from the shell while every other command is unchanged. Completion
scripts now suggest terms after `explain`, and `tests/test_explain.py` checks
content, aliases, JSON, exit codes and the absence of heavy imports.

## Canonical decisions table

Added `src/hydro_freq/decisions.py` as the single source of truth for 16 records:
verified matches, deliberate differences, conventions and one "not verified"
item. The PNG screenshots remain the evidence; the hardcoded `_Numeric/` files
are explicitly excluded. `python3 -m hydro_freq.decisions --sync` regenerates
`DECISIONS.md` and the marked section of `CHEAT_SHEET.md`; `--markdown` prints
the document for review. `hydro-freq explain decisions` prints the full table
and `explain hyfran` prints only the HYFRAN rows, both without importing the
numerical engine. `tests/test_decisions.py` checks evidence paths, key numbers,
renderings, JSON, marker idempotence and the lightweight import guarantee.

Resolved two documentation conflicts while building this: the verified GEV MLE
scale is `14.5090` (engine and screenshot transcription), not `14.5220` as
shown in a user-edited `presentation.md` and an older generated
`NERD_TUTORIAL.md`; the cheat sheet's "Gumbel 122 mm" is the MLE fit, while the
default MoM fit gives 133 mm. The canonical table states both explicitly.
`presentation.md` was left untouched as user-owned.

## Generated facts blocks

Added `src/hydro_freq/canonical.py` as the single source of truth for the
numbers that were previously copied by hand: test count, GEV MLE parameters and
quantiles, the two Gumbel T=100 values, chi-square, AIC/BIC and the recorded
fingerprint. `python3 -m hydro_freq.canonical --sync` re-renders one marked
block in each of `TUTORIAL.md`, `NERD_TUTORIAL.md`, `CHEAT_SHEET.md` and
`CONCEPTS.md`; `--check` reports drift and `--facts` prints the values as JSON.
Only text between `<!-- BEGIN GENERATED FACTS -->` and `<!-- END GENERATED
FACTS -->` is rewritten, so teaching prose and user edits outside it are
preserved. The fingerprint is a labelled historical snapshot, not a live value.

`tests/test_canonical.py` checks marker uniqueness, idempotence, preservation
of surrounding text, CLI output, and that `FACTS.test_count` matches
`pytest --collect-only` — so adding a test now fails loudly until the single
constant is updated and the docs are synced.

## Teaching pass

Added `notebooks/11_sensitivity.ipynb`: with seed 7, it compares the 100-year
estimate across Gumbel/GEV × MoM/MLE/PWM, with and without the last ten years,
and with 100 vs 200 bootstrap replicates. It separates model uncertainty from
Monte Carlo noise, has saved outputs, and needs no downloads. The notebook
series is now twelve and `tests/test_notebooks.py` executes all of them.

Both polished reports now end with a `LEARN MORE` block: `analyze` chooses
`explain` terms from the caveats actually present (return period, parameters,
xi, p-values, chi-square, bootstrap, intervals, AIC), while `select` points to
`select`, `aic`, `bic`, `xi` and `p-value`. JSON/CSV output is unchanged.

`-p -` now writes the plot as PNG bytes to stdout with no text report, so
`hydro-freq analyze ... -p - | icat` works in a kitty terminal. Combining it
with `-j`, `--format` or `--output` is a usage error rather than a silent
override. `save_plot` handles the stream path; file paths still require a
supported suffix.
