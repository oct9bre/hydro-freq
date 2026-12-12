"""Single source of truth for Hydro-Freq conventions and HYFRAN comparisons.

The table below records what was verified, what is a deliberate difference, and
what is simply a convention.  ``DECISIONS.md`` and the generated section of
``CHEAT_SHEET.md`` are produced from this module; edit here, then run
``python3 -m hydro_freq.decisions --sync``.  The module is pure standard
library so ``hydro-freq explain decisions`` stays fast.
"""

from __future__ import annotations

import re
import sys
import textwrap
from dataclasses import dataclass

MATCHED = "Matched"
DIFFERENCE = "Deliberate difference"
CONVENTION = "Convention"
NOT_VERIFIED = "Not verified"
STATUSES = (MATCHED, DIFFERENCE, CONVENTION, NOT_VERIFIED)


@dataclass(frozen=True)
class Decision:
    """One convention, verified result, or documented difference."""

    topic: str
    status: str
    ours: str
    alternative: str
    evidence: str
    detail: str = ""

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-safe representation."""
        return {
            "topic": self.topic,
            "status": self.status,
            "ours": self.ours,
            "alternative": self.alternative,
            "evidence": self.evidence,
            "detail": self.detail,
        }


DECISIONS: tuple[Decision, ...] = (
    Decision(
        topic="AMS sample",
        status=CONVENTION,
        ours="69 annual maxima; final nine repeat earlier values; no rows dropped",
        alternative="HYFRAN input: same 69 values; estimator not recorded",
        evidence="examples/hyfran_reference.json",
        detail="The user confirmed all 69 rows are genuine, including the repeated tail. "
               "Silent exclusion would change the fit, so none is allowed.",
    ),
    Decision(
        topic="GEV MLE parameters",
        status=MATCHED,
        ours="loc=43.8002, scale=14.5090, xi=+0.255857",
        alternative="HYFRAN: u=43.8002, alpha=14.509, k=-0.255857",
        evidence="tests/test_hyfran_screenshots.py",
        detail="Values were transcribed from the HYFRAN result screenshots, not from the "
               "hardcoded _Numeric approximations. Agreement is to printed precision.",
    ),
    Decision(
        topic="GEV MLE quantiles",
        status=MATCHED,
        ours="T=10: 87.9 mm; T=50: 141.0 mm; T=100: 171.0 mm",
        alternative="HYFRAN: 87.9 / 141.0 / 171.0 mm (three significant figures)",
        evidence="examples/hyfran_reference.json",
        detail="All twelve screenshot quantiles agree within the tolerance implied by "
               "HYFRAN's printed precision (0.5 mm here).",
    ),
    Decision(
        topic="GEV shape sign",
        status=CONVENTION,
        ours="xi; xi=0 reduces exactly to Gumbel",
        alternative="HYFRAN prints k=-xi; scipy.stats.genextreme uses c=-xi",
        evidence="tests/test_distributions_gev.py",
        detail="One sign conversion is applied at the boundary. The engine never mixes "
               "the two notations; reports always use xi.",
    ),
    Decision(
        topic="Parameter names",
        status=CONVENTION,
        ours="loc and scale everywhere, including JSON and reports",
        alternative="HYFRAN labels the same quantities u and alpha",
        evidence="docs/concepts.md section 10",
        detail="Same numbers, different names. Aliases u and alpha resolve in "
               "`hydro-freq explain`.",
    ),
    Decision(
        topic="Gumbel MoM (the default)",
        status=MATCHED,
        ours="loc=45.3914, scale=19.0869; T=100 = 133.19 mm",
        alternative="HYFRAN screenshot: u=45.3914, alpha=19.0869; X100=133 mm",
        evidence="tests/test_hyfran_screenshots.py",
        detail="Gumbel defaults to MoM here. The sample standard deviation uses ddof=1, "
               "as required by the Gumbel MoM equations.",
    ),
    Decision(
        topic="Gumbel MLE",
        status=DIFFERENCE,
        ours="loc=45.9299, scale=16.5729; T=100 = 122.17 mm; logL=-306.3638",
        alternative="HYFRAN prints u=45.8308, alpha=16.7675; X100=123 mm; logL=-306.3741",
        evidence="tests/test_hyfran_screenshots.py",
        detail="Our solution satisfies the score equations exactly and has the higher "
               "likelihood. The '122 mm' figure in the cheat sheet is this MLE fit, "
               "not the default MoM fit (133 mm).",
    ),
    Decision(
        topic="GEV MoM",
        status=DIFFERENCE,
        ours="population variance (ddof=0) and biased skewness",
        alternative="HYFRAN uses sample variance (ddof=1) and bias-corrected skewness",
        evidence="tests/test_hyfran_screenshots.py",
        detail="Reproducing HYFRAN's moment convention in a test matches its screenshot "
               "parameters exactly; our published MoM numbers are deliberately not "
               "changed to pretend compatibility.",
    ),
    Decision(
        topic="Chi-square statistic and bins",
        status=MATCHED,
        ours="X2=3.3188; 10 equal-probability bins; df=6",
        alternative="HYFRAN: X2=3.32; 10 classes; ddl=6",
        evidence="tests/test_hyfran_screenshots.py",
        detail="Inner bin edges are fitted quantiles F^-1(j/k), so each bin expects n/k "
               "values. The statistic matches to the printed precision.",
    ),
    Decision(
        topic="Goodness-of-fit p-values",
        status=DIFFERENCE,
        ours="bootstrap-calibrated; parameters refit from each simulated sample",
        alternative="HYFRAN reports asymptotic chi-square p=0.7679",
        evidence="docs/concepts.md section 5",
        detail="Textbook tables are too optimistic after fitting to the same sample. "
               "Our p-value depends on explicit -n and -s; fast `select` shows '—' "
               "rather than an unearned number.",
    ),
    Decision(
        topic="Bootstrap quantile intervals",
        status=NOT_VERIFIED,
        ours="percentile intervals from our own parametric bootstrap",
        alternative="HYFRAN uncertainty settings not recorded in the supplied result",
        evidence="examples/hyfran_reference.json",
        detail="Intervals are reproducible (seed, replicate count, confidence level) but "
               "are not claimed to be HYFRAN intervals.",
    ),
    Decision(
        topic="Return-period convention",
        status=CONVENTION,
        ours="q = 1 - 1/T; quantile x(q) = loc - scale * ln(-ln(q)) for Gumbel",
        alternative="Common shorthand: '100-year flood' means 1% exceedance per year",
        evidence="docs/spec.md",
        detail="A return period is an average waiting time, not a schedule. Hydrological "
               "judgement still decides which periods matter.",
    ),
    Decision(
        topic="Estimator choice",
        status=CONVENTION,
        ours="explicit -e; Gumbel defaults to MoM; AIC/BIC only for MLE fits",
        alternative="No estimator was recorded in the HYFRAN result",
        evidence="README.md",
        detail="The CLI never switches estimators silently, and information criteria are "
               "omitted when the fit did not maximise likelihood.",
    ),
    Decision(
        topic="Model selection",
        status=CONVENTION,
        ours="`select` ranks all families but never picks a winner",
        alternative="With several -T values, comparison is at the longest period only",
        evidence="README.md",
        detail="Use `analyze ... -T ...` to see every requested period side by side. "
               "Fast mode has p-values off by default; -n opts into calibration.",
    ),
    Decision(
        topic="Reproducibility",
        status=CONVENTION,
        ours="explicit seed/replicates/workers; SHA-256 fingerprint; project replay",
        alternative="Combining --project with another analysis option is an error",
        evidence="tests/test_project.py",
        detail="-w changes speed only: with the same seed the numbers are bit-identical "
               "for every worker count. Settings cannot be silently overridden.",
    ),
    Decision(
        topic="GEV shape bound",
        status=CONVENTION,
        ours="xi bounded to (-0.9, 2.0) for numerical stability",
        alternative="Unbounded optimisation is unstable for short samples",
        evidence="docs/spec.md",
        detail="The bound is stated in reports and docs rather than applied invisibly.",
    ),
)


def all_decisions() -> list[Decision]:
    """Return every decision in display order."""
    return list(DECISIONS)


def hyfran_decisions() -> list[Decision]:
    """Return the entries about matching or differing from HYFRAN."""
    return [
        entry
        for entry in DECISIONS
        if entry.status in (MATCHED, DIFFERENCE, NOT_VERIFIED)
    ]


def _wrapped(text: str, width: int, indent: str) -> str:
    return "\n".join(
        textwrap.wrap(
            text, width=width, initial_indent=indent, subsequent_indent=indent
        )
    )


def format_text(
    entries: list[Decision] | None = None, *, width: int = 88
) -> str:
    """Render decisions as a wrapped plain-text list for the CLI."""
    selected = all_decisions() if entries is None else entries
    lines = ["DECISIONS — verified conventions and differences", ""]
    for number, entry in enumerate(selected, start=1):
        lines.append(f"{number}. {entry.topic} [{entry.status}]")
        lines.append(_wrapped(f"Ours: {entry.ours}", width, "   "))
        lines.append(_wrapped(f"Other: {entry.alternative}", width, "   "))
        lines.append(_wrapped(f"Evidence: {entry.evidence}", width, "   "))
        if entry.detail:
            lines.append(_wrapped(entry.detail, width, "   "))
        lines.append("")
    return "\n".join(lines).rstrip()


def _markdown_rows(entries: list[Decision]) -> str:
    return "\n".join(
        f"| {e.topic} | {e.status} | {e.ours} | {e.alternative} | `{e.evidence}` |"
        for e in entries
    )


def format_markdown() -> str:
    """Render the canonical ``DECISIONS.md`` document."""
    return "\n".join(
        [
            "# Hydro-Freq decisions — verified conventions and differences",
            "",
            "> Generated from `src/hydro_freq/decisions.py`. Do not edit by hand;",
            "> edit the module and run `python3 -m hydro_freq.decisions --sync`.",
            "",
            "This is the single source of truth for what was verified against the",
            "HYFRAN screenshots, what is a deliberate difference, and what is simply a",
            "convention. The user-supplied HYFRAN screenshots were the primary evidence",
            "but are not redistributed. Convenience JSON/CSV files accompanying them",
            "were hardcoded approximations and were not used as references.",
            "",
            "## Decision table",
            "",
            "| Topic | Status | Hydro-Freq | HYFRAN / alternative | Evidence |",
            "|---|---|---|---|---|",
            _markdown_rows(all_decisions()),
            "",
            "## Detail",
            "",
            *(f"- **{e.topic}** ({e.status}): {e.detail}" for e in all_decisions()),
            "",
            "## Reading the statuses",
            "",
            "- **Matched** — agrees with the screenshot to printed precision.",
            "- **Deliberate difference** — a different, documented convention or a",
            "  better solution; not claimed to be compatible.",
            "- **Convention** — a choice made explicitly and stated in reports.",
            "- **Not verified** — no reliable reference was supplied; do not claim",
            "  agreement.",
            "",
        ]
    )


_CHEAT_START = "<!-- BEGIN GENERATED DECISIONS -->"
_CHEAT_END = "<!-- END GENERATED DECISIONS -->"


def format_cheatsheet_section() -> str:
    """Render the marked, generated section for ``CHEAT_SHEET.md``."""
    key_topics = {
        "GEV MLE parameters", "Gumbel MLE", "GEV MoM", "Chi-square statistic and bins",
        "Goodness-of-fit p-values", "Bootstrap quantile intervals",
    }
    entries = [e for e in all_decisions() if e.topic in key_topics]
    return "\n".join(
        [
            _CHEAT_START,
            "## Decisions at a glance",
            "",
            "Full table with evidence: `docs/decisions.md` or `hydro-freq explain decisions`.",
            "",
            "| Topic | Status | Hydro-Freq | HYFRAN / alternative |",
            "|---|---|---|---|",
            *(
                f"| {e.topic} | {e.status} | {e.ours} | {e.alternative} |"
                for e in entries
            ),
            "",
            "Screenshots are ground truth; `_Numeric/` files are hardcoded approximations.",
            _CHEAT_END,
        ]
    )


def sync(root: object | None = None) -> list[str]:
    """Regenerate ``DECISIONS.md`` and the marked cheat-sheet section."""
    from pathlib import Path

    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    decisions_path = base / "docs" / "decisions.md"
    decisions_path.write_text(format_markdown(), encoding="utf-8")

    cheat_path = base / "docs" / "cheat-sheet.md"
    text = cheat_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(_CHEAT_START) + r".*?" + re.escape(_CHEAT_END), re.DOTALL
    )
    if pattern.search(text) is None:
        raise ValueError("docs/cheat-sheet.md is missing the generated decision markers")
    updated = pattern.sub(format_cheatsheet_section(), text)
    cheat_path.write_text(updated, encoding="utf-8")
    return [str(decisions_path), str(cheat_path)]


def _main() -> int:
    args = sys.argv[1:]
    if args == ["--sync"]:
        for path in sync():
            print(f"wrote {path}")
        return 0
    if args == ["--markdown"]:
        print(format_markdown())
        return 0
    if args == ["--cheatsheet"]:
        print(format_cheatsheet_section())
        return 0
    if args:
        print(f"error: unknown option '{args[0]}'", file=sys.stderr)
        print("choose from --sync, --markdown, --cheatsheet", file=sys.stderr)
        return 2
    print(format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
