# Hydro-Freq v1 — Architecture

## Principles
Small, readable, notebook-friendly. Separate distribution mathematics, estimators, data input, diagnostics, uncertainty, and presentation. Avoid a speculative plugin framework.

## Suggested layout
```text
Hydro-Freq/
├── AGENTS.md
├── ARCHITECTURE.md
├── IMPLEMENTATION.md
├── SPEC.md
├── TESTING.md
├── TO-DO.md
├── pyproject.toml
├── README.md
├── src/hydro_freq/
│   ├── __init__.py
│   ├── data.py
│   ├── distributions/
│   │   ├── __init__.py
│   │   └── gumbel.py
│   ├── estimation/
│   │   ├── __init__.py
│   │   └── gumbel.py
│   ├── analysis.py
│   ├── plotting_positions.py
│   ├── diagnostics.py
│   ├── uncertainty.py
│   └── report.py
├── tests/
└── examples/
    └── gumbel_notebook_example.ipynb
```
The agent may simplify this layout if justified. Do not create empty modules.

## Responsibilities
- `data.py`: AMS validation and CSV loading; no silent row dropping.
- `distributions/gumbel.py`: pure `cdf`, `sf`, `ppf`, optionally `isf`; no fitting or file I/O.
- `estimation/gumbel.py`: separate `method_of_moments`, `maximum_likelihood`, `probability_weighted_moments`; consistent result structure with `loc`, `scale`, `method`.
- `analysis.py`: return-period tables and observed-value probabilities.
- `plotting_positions.py`: named empirical plotting-position formulas.
- `diagnostics.py`: KS/AD/chi-square statistics and bootstrap calibration.
- `uncertainty.py`: parametric-bootstrap quantile confidence intervals.
- `report.py`: assemble report and JSON-safe output; no statistical formulas.

## Notebook API target
```python
import numpy as np
from hydro_freq.estimation.gumbel import method_of_moments
from hydro_freq.analysis import return_period_table

ams = np.array([120.0, 145.0, 132.0, 167.0, 151.0])
fit = method_of_moments(ams)
table = return_period_table(fit, [2, 5, 10, 20, 50, 100])
display(table)
```

## Dependencies
Runtime: numpy, scipy, pandas.
Development: pytest.
Add plotting libraries only if plotting is explicitly approved later.
