# Changelog

All notable changes to Hydro-Freq are documented here. The format follows
Keep a Changelog; versions use semantic versioning.

## [Unreleased]

### Fixed

- Hardened estimator validation: MoM/PWM/MLE fits reject non-finite
  parameters, invalid support and overflowing moments; GEV and Log-Normal 3P
  MLE use deterministic feasible fallback starts; Pearson III MLE reports its
  interior-maximum failure reason consistently.
- Reports and selection now surface distribution-comparison fit/statistic
  failures, distinguish skipped from failed bootstrap replicates (`n_skipped`),
  and keep KS/AD calibrated results when chi-square bins are unavailable on a
  short sample. Tied plotting positions use average ranks; extremal return
  periods and malformed project/HYFRAN inputs are validated with clear errors.
- Pearson III and log-Pearson III MLE no longer report the method-of-moments
  start as a converged maximum. The optimiser now uses a feasible start and a
  bounded multi-start interior search, and raises `RuntimeError` when no
  interior maximum exists (`|skew| >= 2` has an unbounded likelihood). Log-
  Pearson III now reaches the optimum on the Penobscot and HYFRAN series;
  cross-family comparison keeps a failed family visible with missing statistics
  (`NaN` in text, `null` in JSON) instead of failing the whole analysis. No
  fitted value for other families changes.

### Changed

- Text reports now use a role-based editorial style layer: section rules,
  borderless tables, proportional quantile bars and a shared-axis uncertainty
  bar. Colour is decided from the sink, so `-o FILE` never receives ANSI,
  `NO_COLOR` still wins, and stripping SGR reproduces plain output exactly.
  `--verbose` stays plain by design; its content is unchanged.
- Shell completion covers the new global `--ascii` and `--no-bars` flags.
- Shell completion is generated from one declarative spec shared by bash, zsh
  and fish. It covers every command, `project run|show`, per-command options,
  their value choices (families, estimators, formats, plot kinds, `explain`
  terms) and file paths. `--install-completion SHELL` installs it with one line
  in the shell startup file; `--print-completion SHELL` prints the script.

### Note

- `docs/demo.cast` was recorded before this output change; it shows the old
  plain report and has not been re-recorded.

## [0.1.0] - 2026-12-11

### Added

- Eight distribution families (Gumbel, GEV, Normal, Log-Normal, Log-Normal 3P,
  Gamma, Pearson III, Log-Pearson III) with MLE, MoM and PWM estimators.
- Return-period tables, empirical plotting positions, bootstrap percentile
  intervals, and KS / Anderson-Darling / chi-square goodness of fit with
  bootstrap-calibrated p-values.
- Unix-style CLI with `analyze`, `compare`, `hyfran`, `project`, `plot`,
  `select` and `explain`: friendly errors, exit codes 0/1/2, clean JSON/CSV,
  a polished default report with `-V` for full detail, and lazy imports.
- Reproducible projects: explicit settings, SHA-256 fingerprints and exact
  replay. Seeds, replicate counts and worker counts are never hidden.
- `DECISIONS.md` and `canonical.py`: one source of truth for verified claims
  and shared numbers, with `--sync` / `--check` and drift tests.
- Twelve executed tutorial notebooks, a recipe book, cheat sheet, terminal
  slide deck, asciinema recording, and an instant `explain <term>` command.
- MIT license, NOTICE and changelog.

### Validation

- 557 automated tests, including SciPy cross-checks and execution of every
  notebook. GEV MLE matches the supplied HYFRAN screenshots to printed
  precision; `DECISIONS.md` records the two deliberate differences.

### Limitations

- Validated on one 69-value sample; no claim of exact HYFRAN or regulatory
  compatibility. Bootstrap intervals are our own percentile intervals.
- No GUI, database, GIS, web service or automatic model selection.
