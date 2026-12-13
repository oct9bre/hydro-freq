# Penobscot River AMS — 30 water years (real public data)

## Source

- Gauge: **USGS 01013500 — Penobscot River at Medway, Maine**
- Endpoint: `https://nwis.waterdata.usgs.gov/nwis/peak?site_no=01013500&agency_cd=USGS&format=rdb`
- Retrieved: 2026-12-13
- Native units: ft³/s (cfs). Converted to m³/s by multiplying by **0.028316846592**.
- File: `examples/ams_penobscot_30yr.csv` (columns `year`, `flow`; `flow` in m³/s)

## Annual-maximum selection

USGS peak records can contain more than one peak per calendar year. Each record
was assigned to a **water year** (October–September; a peak in Oct–Dec belongs
to the following water year). For each water year WY1996–WY2025, the single
largest instantaneous peak was kept. All 30 water years in the window have at
least one peak, so the result is a genuine 30-value annual maximum series (AMS).

The values were selected from the public record; none were discarded silently.
Note that this is an *instantaneous peak* AMS, which may differ from a daily-mean
or volume-based AMS convention used elsewhere.
