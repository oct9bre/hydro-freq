# Hydro-Freq examples — 30-year annual-maximum analysis

This folder contains a complete, reproducible demonstration of Hydro-Freq on a
30-year annual maximum series (AMS). All flows are in **m³/s**.

Hydro-Freq is a small Python library and command-line tool for flood-frequency
analysis. It fits an AMS with Gumbel (EV1) and seven other distributions, reports
return-period quantiles, goodness-of-fit tests, bootstrap uncertainty intervals,
and cross-family evidence. Settings and seeds are recorded in every output so a
run can be reproduced exactly.

## Files

### Data and provenance
| File | What it is |
|---|---|
| `ams_penobscot_30yr.csv` | Real public data: USGS gauge 01013500 (Penobscot River, Maine), water years 1996–2025, largest instantaneous peak per water year, cfs → m³/s. Columns `year,flow`. |
| `ams_penobscot_30yr.md` | Provenance: source URL, retrieval date, selection rule and conversion factor. |
| `ams_penobscot_mock_30yr.csv` | Synthetic mock: 30 draws from a Gumbel fitted to the real series, `numpy.random.default_rng(7)`. **Not observations.** |
| `ams_penobscot_mock_30yr.md` | How the mock was generated (fit parameters, seed, generator). |

### Readable summary
| File | What it is |
|---|---|
| `ams_30yr_analysis.md` | The main report: fit parameters, return-period tables, 2/10/50/100-year estimates, GOF p-values, uncertainty bands, AIC/BIC ranking, caveats and re-run commands. **Start here.** |
| `ams_penobscot_colored_mle.html`, `ams_penobscot_colored_mom.html`, `ams_penobscot_colored_select.html` | The three reports rendered as coloured web pages — open in a browser. |
| `ams_penobscot_colored_mle.txt`, `ams_penobscot_colored_mom.txt`, `ams_penobscot_colored_select.txt` | The same reports with raw ANSI colour codes — use `cat` in a colour-capable terminal. |
| `ams_penobscot_return_period.svg`, `ams_penobscot_frequency.svg` | Return-period curve with bootstrap band, and frequency plot. |

### Full machine-readable outputs
| File | What it is |
|---|---|
| `ams_penobscot_mle.json`, `ams_penobscot_mock_mle.json` | Full Gumbel MLE reports: fit, return periods, diagnostics, 95% bootstrap intervals, settings and fingerprint. |
| `ams_penobscot_compare.json` | All eight families fitted by MLE with AIC/BIC/KS/AD/chi-square. |
| `ams_penobscot_select.json` | Guided model-selection evidence (ΔAIC/ΔBIC, notes). |
| `ams_penobscot_project.json` | Saved reproducible project; rerun with `hydro-freq project run`. |
| `ams_penobscot_project_run.json` | Output of that rerun, including the SHA-256 fingerprint. |

## Quick start

From a checkout of the repository:

```bash
cd hydro-freq
python3 -m pip install -e .
```

Run the main Gumbel MLE analysis (the numbers behind the report):

```bash
PYTHONPATH=src python3 -m hydro_freq.cli analyze examples/ams_penobscot_30yr.csv \
  -c flow --year-column year -d gumbel -e mle \
  -T 2 5 10 20 50 100 --diagnostics --intervals \
  -n 1000 -s 7 --confidence-level 0.95 -j
```

If `hydro-freq` is installed, the `PYTHONPATH=src python3 -m hydro_freq.cli` prefix
can be replaced by `hydro-freq`.

Compare all distributions, and see the selection evidence:

```bash
PYTHONPATH=src python3 -m hydro_freq.cli compare examples/ams_penobscot_30yr.csv -c flow -e mle -j
PYTHONPATH=src python3 -m hydro_freq.cli select  examples/ams_penobscot_30yr.csv -c flow -e mle -T 2 10 50 100 -j
```

Rerun the saved project exactly:

```bash
PYTHONPATH=src python3 -m hydro_freq.cli project run examples/ams_penobscot_project.json -j
```

Run the test suite (614 tests):

```bash
python3 -m pytest
```

## Using your own data

Any CSV with a header row and a numeric flow column works, for example:

```csv
year,flow
1996,308.6536
1997,294.4952
1998,280.6199
```

```bash
PYTHONPATH=src python3 -m hydro_freq.cli analyze your_data.csv \
  -c flow --year-column year -d gumbel -e mle \
  -T 2 10 50 100 --diagnostics --intervals -n 1000 -s 7 -j
```

Include a header — a file whose first line is a number is read by pandas as a
header, so that number becomes the column name and is not analysed. Missing,
non-finite and invalid values are rejected, not silently dropped.

Useful things to explore: `hydro-freq explain return period`,
`hydro-freq explain --list`, and `hydro-freq --help`.

## Notes for a reviewer

- The mock series is synthetic and its parameters came from the real series; it
  is not an independent validation.
- 30 years is a short record for 100-year estimation; the bootstrap intervals
  are correspondingly wide.
- Goodness-of-fit p-values are bootstrap-calibrated with an explicit seed and
  replicate count, not naive `scipy.stats.kstest` values.
- AIC/BIC across families are comparable only because every family was fitted by
  MLE on the same sample. The tool ranks evidence; it does not choose a model.
- No exact HYFRAN compatibility is claimed here.
