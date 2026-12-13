# Penobscot River mock AMS — 30 synthetic years

This file is **synthetic mock data**, not observations. It must not be reported
as measured streamflow.

## Generation

1. The real 30-year AMS in `ams_penobscot_30yr.csv` was fitted with the Gumbel
   MoM estimator (`hydro_freq.estimation.gumbel.method_of_moments`):
   - `loc` = 223.00773159745205 m³/s
   - `scale` = 68.46270953039586 m³/s
2. Exactly 30 values were drawn from `scipy.stats.gumbel_r` with those parameters.
3. Random seed: **7** (`numpy.random.default_rng(7)`), so the series is fully
   reproducible.
4. Years are the same labels WY1996–WY2025; the values are draws, not real peaks.
5. Values rounded to 4 decimal places for storage only; fitting uses the stored
   values as-is.

File: `examples/ams_penobscot_mock_30yr.csv` (columns `year`, `flow`; m³/s).
