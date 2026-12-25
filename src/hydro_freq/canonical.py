"""Canonical numbers shared by the generated blocks in the prose docs.

``DECISIONS.md`` already records *what* was verified.  This module records the
few numbers that were previously copied by hand into ``TUTORIAL.md``,
``NERD_TUTORIAL.md``, ``CHEAT_SHEET.md`` and ``CONCEPTS.md``.  Edit a value
here, run ``python3 -m hydro_freq.canonical --sync``, and every marked block is
re-rendered.  Text outside the markers is never touched.

Fingerprints are deliberately kept as *labelled snapshots*: they describe one
historical run and are not regenerated from the current code.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

BEGIN = "<!-- BEGIN GENERATED FACTS -->"
END = "<!-- END GENERATED FACTS -->"


@dataclass(frozen=True)
class Facts:
    """Verified values and the settings behind the recorded fingerprint."""

    test_count: int = 662
    gev_loc: float = 43.8002
    gev_scale: float = 14.5090
    gev_xi: float = 0.255857
    gev_q10: float = 87.95
    gev_q50: float = 140.98
    gev_q100: float = 171.08
    gumbel_mom_t100: float = 133.19
    gumbel_mle_t100: float = 122.17
    chi2: float = 3.3188
    chi2_hyfran: float = 3.32
    chi2_bins: int = 10
    chi2_df: int = 6
    hyfran_alpha: float = 14.509
    hyfran_k: float = -0.255857
    aic: float = 613.19
    bic: float = 619.89
    fingerprint: str = (
        "fea85dc225b2fc4e9cb496b014b9d23700bb560011f68258e916673d06fb9f9a"
    )
    fingerprint_settings: str = (
        "-d gev -e mle -T 10 50 100 --diagnostics --intervals "
        "--confidence-level 0.9 -n 300 -s 7 --n-bins 10"
    )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe representation of every canonical value."""
        return asdict(self)


FACTS = Facts()


def _scale() -> str:
    """Print the canonical scale with its four documented decimals."""
    return f"{FACTS.gev_scale:.4f}"


def _summary() -> str:
    f = FACTS
    return (
        f"GEV MLE: loc={f.gev_loc}, scale={_scale()}, xi={f.gev_xi}; "
        f"T=10/50/100 = {f.gev_q10}/{f.gev_q50}/{f.gev_q100} mm; "
        f"chi-square {f.chi2} (df={f.chi2_df}, HYFRAN printed {f.chi2_hyfran}); "
        f"Gumbel at T=100: MoM {f.gumbel_mom_t100} mm, MLE {f.gumbel_mle_t100} mm."
    )


def tutorial_block() -> str:
    """Generated block for the end of ``TUTORIAL.md``."""
    return "\n".join(
        [
            f"Run `python3 -m pytest` at any time: {FACTS.test_count} automated tests",
            "cover every module used above, including execution of all twelve tutorial",
            "notebooks. Verified reference values: " + _summary(),
            "Provenance and deliberate differences: `docs/decisions.md`.",
        ]
    )


def nerd_block() -> str:
    """Generated block for the quick-reference section of ``NERD_TUTORIAL.md``."""
    f = FACTS
    return "\n".join(
        [
            f"Verification: `{FACTS.test_count} tests passing` — " + _summary(),
            "",
            "| Item | Canonical value |",
            "|---|---|",
            f"| Tests | `python3 -m pytest` ({f.test_count} passing) |",
            f"| GEV MLE | `loc={f.gev_loc}, scale={_scale()}, xi=+{f.gev_xi}` |",
            f"| HYFRAN labels | `u={f.gev_loc}, alpha={f.hyfran_alpha}, k={f.hyfran_k}` |",
            f"| GEV T=10 / 50 / 100 | `{f.gev_q10} / {f.gev_q50} / {f.gev_q100} mm` |",
            f"| Gumbel T=100 | MoM `{f.gumbel_mom_t100} mm`; MLE `{f.gumbel_mle_t100} mm` |",
            f"| χ² | `{f.chi2}`, {f.chi2_bins} bins, `df={f.chi2_df}` — HYFRAN `{f.chi2_hyfran}` |",
            f"| AIC / BIC | `{f.aic} / {f.bic}` (GEV MLE) |",
            "",
            "Full provenance: `docs/decisions.md` or `hydro-freq explain decisions`.",
        ]
    )


def cheatsheet_block() -> str:
    """Generated 'Numbers to remember' section for ``CHEAT_SHEET.md``."""
    f = FACTS
    return "\n".join(
        [
            "## Numbers to remember",
            "",
            "| Item | Value |",
            "|---|---|",
            "| `q = 1 − 1/T` | 100-year = **1% exceedance in any one year** |",
            f"| GEV MLE | `loc={f.gev_loc}`, `scale={_scale()}`, `xi=+{f.gev_xi}` |",
            f"| HYFRAN labels | `u={f.gev_loc}`, `alpha={f.hyfran_alpha}`, `k={f.hyfran_k} = −xi` |",
            f"| T = 10 / 50 / 100 | **{f.gev_q10} / {f.gev_q50} / {f.gev_q100} mm** |",
            f"| Gumbel MoM (default) at T = 100 | **{f.gumbel_mom_t100} mm** — `xi = 0`, lighter tail than GEV |",
            f"| Gumbel MLE at T = 100 | **{f.gumbel_mle_t100} mm** — exact solution; HYFRAN printed 123 mm |",
            f"| χ² | `{f.chi2}`, {f.chi2_bins} bins, `df={f.chi2_df}` — HYFRAN printed `{f.chi2_hyfran}` |",
            f"| AIC / BIC | `{f.aic} / {f.bic}` (GEV MLE) |",
            "",
            f"Snapshot fingerprint from the recorded run (`{f.fingerprint_settings}`):",
            f"`{f.fingerprint}`. This is evidence of one historical run, not a live value.",
        ]
    )


def concepts_block() -> str:
    """Generated test-count line for ``CONCEPTS.md``."""
    return "\n".join(
        [
            f"The full suite is `python3 -m pytest` ({FACTS.test_count} tests at the",
            "time of writing, including the twelve tutorial notebooks). Verified",
            "reference values: " + _summary(),
        ]
    )


RENDERERS = {
    "docs/tutorial.md": tutorial_block,
    "docs/nerd-tutorial.md": nerd_block,
    "docs/cheat-sheet.md": cheatsheet_block,
    "docs/concepts.md": concepts_block,
}


def _pattern() -> re.Pattern[str]:
    return re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)


def _expected(text: str, name: str) -> str:
    matches = list(_pattern().finditer(text))
    if len(matches) != 1:
        raise ValueError(f"{name} must contain exactly one generated-facts marker pair")
    replacement = f"{BEGIN}\n{RENDERERS[name]()}\n{END}"
    return _pattern().sub(lambda _: replacement, text, count=1)


def sync(root: object | None = None) -> list[str]:
    """Re-render every generated block; leave all other text untouched."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    written: list[str] = []
    for name, _render in RENDERERS.items():
        path = base / name
        original = path.read_text(encoding="utf-8")
        updated = _expected(original, name)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
        written.append(str(path))
    return written


def check(root: object | None = None) -> list[str]:
    """Return the docs whose generated block is out of date."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    stale: list[str] = []
    for name in RENDERERS:
        path = base / name
        text = path.read_text(encoding="utf-8")
        if text != _expected(text, name):
            stale.append(name)
    return stale


def _main(argv: list[str]) -> int:
    if argv == ["--sync"]:
        for path in sync():
            print(f"checked {path}")
        return 0
    if argv == ["--check"]:
        stale = check()
        if stale:
            print("out of date: " + ", ".join(stale), file=sys.stderr)
            return 1
        print(f"all {len(RENDERERS)} generated blocks are up to date")
        return 0
    if argv == ["--facts"]:
        print(json.dumps(FACTS.to_dict(), indent=2, sort_keys=True))
        return 0
    if not argv:
        print(_summary())
        print("Options: --sync, --check, --facts")
        return 0
    print(f"error: unknown option '{argv[0]}'", file=sys.stderr)
    print("choose from --sync, --check, --facts", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
