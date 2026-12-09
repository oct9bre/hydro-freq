# Agent Instructions — Hydro-Freq

## Mission
Build Hydro-Freq v1: a small, reliable Python tool for annual-maximum-series (AMS) flood-frequency analysis using the Gumbel (EV1) distribution. The user is learning hydrological frequency analysis, so code must be understandable, explicit, and testable.

## First actions
1. Inspect the repository and read `TO-DO.md`.
2. Preserve existing work; do not overwrite or delete files without explaining why.
3. Report the current state and a minimal implementation plan.
4. Implement `SPEC.md` in the order in `IMPLEMENTATION.md`.

## Scope
- Gumbel only in v1. Do not implement GEV yet.
- No GUI, TUI, database, GIS, web service, or cloud features.
- Keep the API small and avoid speculative abstractions.
- Production calculations belong in importable Python modules, not only in notebooks.

## Engineering rules
- Python with type hints and clear docstrings.
- Use NumPy and SciPy for numerical work; Pandas for tables/input where useful.
- Validate input; never silently discard missing, non-finite, or invalid observations.
- Never silently change estimator, sample, plotting-position formula, confidence level, or bootstrap settings.
- Make randomised procedures reproducible with explicit `random_state`.
- Do not round intermediate calculations.
- Use `loc` and `scale` in code; explain that HYFRAN may label them `u` and `alpha`.
- Do not claim exact HYFRAN compatibility until sample selection, estimator conventions, return periods, and uncertainty method are matched.
- If a convention is ambiguous, document it and ask rather than guessing.

## Numerical reference
Use the Gumbel maximum-value distribution, equivalent to `scipy.stats.gumbel_r`:
- CDF: F(x) = exp(-exp(-(x - loc) / scale))
- Quantile: x(q) = loc - scale * ln(-ln(q))
- scale > 0
- q = 1 - 1/T for return period T > 1.

## Delivery
- Add automated tests for all core functions.
- Cross-check CDF/quantile against `scipy.stats.gumbel_r`.
- Run the full test suite and report the command/result.
- Summarise files, features, tests, and limitations.
