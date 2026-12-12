# Hydro-Freq documentation

Start with the [repository README](../README.md) for installation and the CLI.

| Document | What it answers |
|---|---|
| [tutorial.md](tutorial.md) | How do I get a result, step by step? |
| [concepts.md](concepts.md) | What do the words and formulas mean? |
| [nerd-tutorial.md](nerd-tutorial.md) | Which command do I type? |
| [cheat-sheet.md](cheat-sheet.md) | What are the numbers and gotchas on one page? |
| [decisions.md](decisions.md) | What was verified, what differs, what is convention? |
| [conventions.md](conventions.md) | Formulas and estimator details for all eight families |
| [spec.md](spec.md) | Exact rules and conventions |
| [testing.md](testing.md) | Verification protocol and cross-checks |
| [presentation.md](presentation.md) | Terminal slide deck |
| [demo.cast](demo.cast) | Recorded CLI walkthrough |

The [notebook course](../notebooks/README.md) is the beginner path: twelve
executed notebooks from `00_quickstart` to `11_sensitivity`.

Shared numbers live in `src/hydro_freq/canonical.py`; verified claims live in
`src/hydro_freq/decisions.py`. Do not hand-edit generated blocks — run
`python3 -m hydro_freq.canonical --sync` and
`python3 -m hydro_freq.decisions --sync` instead.
