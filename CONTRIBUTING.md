# Contributing to Hydro-Freq

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/oct9bre/hydro-freq.git
cd hydro-freq
python3 -m pip install -e '.[dev]'
```

Quote `.[dev]` in zsh — unquoted, the shell treats it as a glob.

## Before you open a pull request

```bash
python3 -m pytest
python3 -m hydro_freq.canonical --check
```

Add tests for every behaviour change. Do not hand-edit generated blocks in
`docs/`; edit `src/hydro_freq/canonical.py` or `decisions.py` and run
`--sync`.

## Conventions

- Production calculations live in `src/hydro_freq/`; the CLI is thin.
- Validate input; never silently drop a value or change a setting.
- Every result-changing choice is explicit and recorded in the fingerprint.
- stdout is data, stderr is diagnostics, exit codes are 0/1/2.
- No GUI, database, GIS, web service or automatic model selection.

See [docs/decisions.md](docs/decisions.md) for exactly what is verified.
