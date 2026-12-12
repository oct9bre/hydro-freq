# Hydro-Freq notebook tutorial

A hands-on course that starts with one number and ends with everything the engine can do. No hydrology or Python background assumed.

> **New here?** Open [`00_quickstart.ipynb`](00_quickstart.ipynb) first. It takes five minutes.

## The series

| # | Notebook | What you'll be able to do |
|---|---|---|
| 00 | [Quickstart](00_quickstart.ipynb) | Load data, fit Gumbel, get the 100-year flood, draw one plot. |
| 01 | [Your data](01_your_data.ipynb) | Understand an annual maximum series; validate values; exclude years explicitly; compare plotting positions. |
| 02 | [Estimators](02_estimators.ipynb) | Explain MLE, MoM and PWM and see how their answers differ. |
| 03 | [Eight families](03_distributions.ipynb) | Fit Gumbel, GEV, Normal, Log-Normal, Log-Normal 3P, Gamma, Pearson III and Log-Pearson III; see what tail shape does. |
| 04 | [Return periods & uncertainty](04_return_periods_uncertainty.ipynb) | Read `q = 1 − 1/T`, produce bootstrap confidence intervals, understand seeds. |
| 05 | [Goodness of fit](05_goodness_of_fit.ipynb) | Read KS, Anderson–Darling and chi-square; set bins and degrees of freedom. |
| 06 | [Model selection](06_model_selection.ipynb) | Use `compare` and `select`, interpret ΔAIC/BIC, and defend a choice. |
| 07 | [Reproducible projects](07_projects_reproducibility.ipynb) | Save an analysis, verify its fingerprint, replay it exactly. |
| 08 | [HYFRAN validation](08_hyfran_validation.ipynb) | See the real screenshot comparison and the two documented convention differences. |
| 09 | [Recipe book](09_recipe_book.ipynb) | Copy-paste solutions for every common task, with terminal equivalents. |
| 10 | [Case study: my_data.csv](10_case_study_my_data.ipynb) | Your real dataset end to end: load, fit, GOF, intervals, model choice and a saved project. |
| 11 | [Sensitivity](11_sensitivity.ipynb) | See how the 100-year estimate moves with estimator, record length and replicate count — model uncertainty vs Monte Carlo noise. |

## How to open them

Any of these work:

- **JupyterLab / Notebook:** `jupyter lab` (or `jupyter notebook`) from the repository root, then open `notebooks/`.
- **VS Code:** open a `.ipynb` file and pick the Python 3 kernel.
- **Just read them:** GitHub and nbviewer render the saved outputs, including the figures. No kernel needed.

The notebooks import the local `src/` package automatically, so you do not need to install anything. NumPy, SciPy, Pandas and Matplotlib are already present.

`sample_data.csv` holds 24 annual peak flows (mm). `sample_data_with_flags.csv` adds an `active` column for the exclusion example. Neither file needs downloading.

## Running everything

Every notebook was executed before being saved, so the outputs you see are real and reproducible: all random steps use an explicit seed. To check that they still run after a code change:

```bash
python3 -m pytest tests/test_notebooks.py -q
python3 -m pytest                       # whole suite, notebooks included
```

## Notebooks and the CLI

Every Python call has a terminal twin, shown in a code box nearby:

```bash
hydro-freq analyze sample_data.csv -c flow -d gev -e mle -T 10 100 --json
```

The CLI follows Unix conventions: stdout is data, stderr is diagnostics, exit codes are 0 (success), 1 (error) and 2 (usage). Run `hydro-freq --help` for the full command list.

## Where to go deeper

- [`../docs/tutorial.md`](../docs/tutorial.md) — the same workflow as a linear text walkthrough.
- [`../docs/concepts.md`](../docs/concepts.md) — plain-language theory.
- [`../README.md`](../README.md) — full API and CLI reference, conventions and limitations.
- [`../docs/spec.md`](../docs/spec.md) / [`../docs/testing.md`](../docs/testing.md) — exact rules and verification protocol.
