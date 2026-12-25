"""Unix-style command-line interface for Hydro-Freq.

Conventions: stdout carries data only, stderr carries diagnostics, exit 0 means
success, 1 means a data/runtime error and 2 means a usage error.  The original
single-command form is kept as an alias for ``analyze``.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn, Sequence

from hydro_freq.style import Style, choose_style, clamp_width, visible

from hydro_freq.completion import SHELLS

# Thousands of small optimisations run faster with one BLAS thread per process:
# multi-threaded BLAS burns extra cores without a meaningful speed gain here,
# and would oversubscribe the CPU when -w starts several workers.
for _thread_var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "FLEXIBLAS_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

from hydro_freq.decisions import (
    all_decisions,
    format_text as format_decisions,
    hyfran_decisions,
)
from hydro_freq.explanations import (
    all_terms,
    format_index,
    format_term,
    lookup,
    suggest,
)

VERSION = "hydro-freq 0.1.0"
SUBCOMMANDS = (
    "analyze", "compare", "hyfran", "project", "plot", "select", "explain",
)
COLOR_CHOICES = ("auto", "always", "never")
FORMAT_CHOICES = ("text", "json", "csv")


@dataclass(frozen=True)
class GlobalSettings:
    """Flags stripped from argv before subparsers see it."""

    color: str = "auto"
    ascii_only: bool = False
    bars: bool = True
PLOT_KINDS = ("frequency", "return-period", "comparison", "qq")

_ENGINE_LOADED = False


def _load_engine() -> None:
    """Import the numerical engine on first use.

    ``explain`` needs none of these modules, so keeping them out of module
    scope lets it answer in milliseconds instead of paying the SciPy/Pandas
    startup cost.  Every other command reaches the engine through
    :func:`build_parser`, which calls this idempotent loader first.
    """
    global _ENGINE_LOADED
    global distributions, DEFAULT_REFERENCE, compare_hyfran_reference, format_comparison
    global AMSData, load_ams_csv, ESTIMATORS, PLOTTING_POSITION_FORMULAS
    global AnalysisConfig, HydrologicalDataset, Project, load_dataset_csv
    global load_project, run_project, save_project
    global format_report_polished, format_report_text, report_to_dict
    global format_selection, format_selection_polished, model_selection_report
    if _ENGINE_LOADED:
        return
    from hydro_freq import distributions
    from hydro_freq.compare import (
        DEFAULT_REFERENCE, compare_hyfran_reference, format_comparison,
    )
    from hydro_freq.data import AMSData, load_ams_csv
    from hydro_freq.estimation import ESTIMATORS
    from hydro_freq.plotting_positions import PLOTTING_POSITION_FORMULAS
    from hydro_freq.project import (
        AnalysisConfig, HydrologicalDataset, Project, load_dataset_csv,
        load_project, run_project, save_project,
    )
    from hydro_freq.report import (
        format_report_polished, format_report_text, report_to_dict,
    )
    from hydro_freq.selection import (
        format_selection, format_selection_polished, model_selection_report,
    )
    _ENGINE_LOADED = True


_ALL_OPTIONS: set[str] = set()
_ALL_ACTIONS: list[argparse.Action] = []


def _fail_usage(message: str, hint: str = "Try 'hydro-freq --help' for commands.") -> NoReturn:
    """Print a short usage error and exit with the documented code 2."""
    print(f"hydro-freq: error: {message}", file=sys.stderr)
    print(hint, file=sys.stderr)
    raise SystemExit(2)


def _parser_flags(parser: argparse.ArgumentParser) -> list[str]:
    return [flag for action in parser._actions for flag in action.option_strings]


def _collect_options(parser: argparse.ArgumentParser) -> None:
    """Remember every option across parsers; argparse reports extras at the root."""
    _ALL_OPTIONS.update(_parser_flags(parser))
    _ALL_ACTIONS.extend(parser._actions)
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict):
            for child in choices.values():
                _collect_options(child)


def _action_for_flags(flags: str) -> argparse.Action | None:
    first = flags.split("/")[0]
    for action in _ALL_ACTIONS:
        if first in action.option_strings:
            return action
    return None


def _flag_label(parser: argparse.ArgumentParser, flags: str) -> str:
    """Return a readable label for an option such as '-e/--estimator'."""
    first = flags.split("/")[0]
    for action in parser._actions:
        if first in action.option_strings:
            return first
    return flags


def _suggest_option(
    parser: argparse.ArgumentParser, unknown: str, value: str | None
) -> str | None:
    """Suggest a known option without ever silently correcting the user's input."""
    # Never suggest the token the user already typed: with all parsers known,
    # an option valid elsewhere would otherwise "match" itself.
    flags = sorted((_ALL_OPTIONS | set(_parser_flags(parser))) - {unknown})
    if unknown.startswith("--"):
        close = difflib.get_close_matches(unknown, flags, n=1, cutoff=0.6)
        if close:
            return close[0]
    # A value that is one of another option's choices is a strong hint:
    # '-r mle' almost certainly meant '-e mle'.
    if value is not None:
        for action in _ALL_ACTIONS:
            if action.choices and value in {str(choice) for choice in action.choices}:
                suggestion = (
                    action.option_strings[0] if action.option_strings else action.dest
                )
                if suggestion != unknown:
                    return suggestion
    close = difflib.get_close_matches(unknown, flags, n=1, cutoff=0.6)
    return close[0] if close else None


def _friendly_error(parser: argparse.ArgumentParser, message: str) -> str:
    """Turn an argparse error into one concise, actionable line."""
    if message.startswith("unrecognized arguments: "):
        tokens = message.split(": ", 1)[1].split()
        if not tokens:
            return "unexpected argument"
        if not tokens[0].startswith("-"):
            return (
                f"unexpected argument '{tokens[0]}' "
                "(check the command order or CSV path)"
            )
        unknown = tokens[0]
        value = tokens[1] if len(tokens) > 1 else None
        # -d/--distribution is only registered for analyze/plot; any parser
        # that rejects it benefits from the same pointer to the right command.
        if unknown in ("-d", "--distribution"):
            return (
                "-d is not valid for select; it fits every family "
                "(use 'analyze -d <family>')"
            )
        suggestion = _suggest_option(parser, unknown, value)
        text = f"unrecognized option '{unknown}'"
        return f"{text} (did you mean '{suggestion}'?)" if suggestion else text

    if "invalid float value: '-'" in message and "return-periods" in message:
        return (
            "invalid return period '-' (a lone '-' means CSV from stdin; "
            "remove the trailing '-')"
        )

    match = re.match(
        r"argument ([^:]+): invalid choice: '([^']*)'"
        r"(?:, maybe you meant '([^']*)'\?)? \(choose from (.+)\)",
        message,
    )
    if match:
        flags, value, suggestion, raw_choices = match.groups()
        choices = ", ".join(re.findall(r"'([^']*)'", raw_choices))
        action = _action_for_flags(flags)
        name = action.dest.replace("_", " ") if action else flags
        text = f"invalid {name} '{value}'; choose from {choices}"
        return f"{text} (did you mean '{suggestion}'?)" if suggestion else text

    match = re.match(r"argument ([^:]+): expected one argument", message)
    if match:
        return f"{_flag_label(parser, match.group(1))} needs a value"

    match = re.match(r"argument ([^:]+): invalid (int|float) value: '([^']*)'", message)
    if match:
        flags, kind, value = match.groups()
        label = "integer" if kind == "int" else "number"
        return f"invalid {label} for {_flag_label(parser, flags)}: '{value}'"
    return message


class FriendlyArgumentParser(argparse.ArgumentParser):
    """Parser that reports typos in one line instead of dumping full usage."""

    def error(self, message: str) -> NoReturn:
        text = _friendly_error(self, message)
        self.exit(2, f"{self.prog}: error: {text}\nTry '{self.prog} --help' for options.\n")


EXAMPLES = """examples:
  hydro-freq analyze data.csv -c flow -d gev -e mle -T 10 100 -j
  hydro-freq compare data.csv -c flow -e mle
  hydro-freq explain p-value
  hydro-freq explain --list
  hydro-freq hyfran --json
  hydro-freq project run analysis.json
  echo 'flow\\n12\\n15\\n18' | hydro-freq analyze - -c flow
"""


def _add_io_flags(parser: argparse.ArgumentParser, *, csv: bool = True) -> None:
    if csv:
        parser.add_argument("csv", nargs="?", help="CSV path, or - for stdin")
    parser.add_argument("-c", "--value-column", help="Value column label")
    parser.add_argument("--year-column", help="Column containing calendar years")
    parser.add_argument("--inclusion-column", help="Column marking active rows")
    parser.add_argument("--active-marker", help="Explicit active token")
    parser.add_argument("--inactive-marker", help="Explicit inactive token")
    parser.add_argument("--name", help="Dataset name")
    parser.add_argument("--units", help="Dataset units")
    parser.add_argument("--period", help="Dataset period")
    parser.add_argument("--source", help="Dataset source")
    parser.add_argument("-P", "--project", metavar="PATH", help="Run a saved project")
    parser.add_argument("-S", "--save-project", metavar="PATH", help="Save project to PATH")
    parser.add_argument("-o", "--output", metavar="PATH", help="Write output to PATH")
    parser.add_argument("-j", "--json", action="store_true", help="Emit JSON")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout")
    parser.add_argument(
        "-f", "--format", choices=FORMAT_CHOICES, default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--explain", action="store_true", help="Add plain-language notes to text output"
    )
    parser.add_argument(
        "-V", "--verbose", action="store_true",
        help="Show the full technical text report instead of the polished summary",
    )


def _add_compare_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-e", "--estimator", choices=sorted(ESTIMATORS), default="mle",
        help="Estimator used for every family",
    )
    parser.add_argument(
        "-T", "--return-periods", nargs="+", type=float,
        help="Return periods in years",
    )


def _add_analysis_flags(
    parser: argparse.ArgumentParser,
    *,
    include_compare: bool = True,
    include_diagnostics: bool = True,
) -> None:
    parser.add_argument(
        "-d", "--distribution", choices=distributions.available_families(),
        default="gumbel", help="Distribution family",
    )
    parser.add_argument(
        "-e", "--estimator", choices=sorted(ESTIMATORS), default="mom",
        help="Parameter estimator",
    )
    parser.add_argument(
        "-T", "--return-periods", nargs="+", type=float, help="Return periods in years"
    )
    parser.add_argument(
        "--plotting-position", choices=sorted(PLOTTING_POSITION_FORMULAS),
        help="Include empirical plotting positions",
    )
    if include_diagnostics:
        parser.add_argument(
            "--diagnostics", action="store_true",
            help="Include KS/AD/chi-square bootstrap p-values",
        )
        parser.add_argument(
            "--n-bins", type=int, default=None,
            help="Number of equal-probability chi-square bins (default: 10, or fewer for small samples)",
        )
    parser.add_argument(
        "--intervals", action="store_true", help="Include bootstrap percentile intervals"
    )
    if include_compare:
        parser.add_argument(
            "--compare", action="store_true", help="Compare all distribution families"
        )
    parser.add_argument(
        "-n", "--bootstrap", type=int, default=1000, help="Bootstrap replicates"
    )
    parser.add_argument("-s", "--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--confidence-level", type=float, default=0.95, help="Confidence level"
    )


def _add_plot_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p", "--plot", metavar="PATH",
        help="Save a plot to PATH ('-' writes PNG bytes to stdout, no text report)",
    )
    parser.add_argument(
        "--plot-kind", choices=PLOT_KINDS, default="frequency", help="Which plot to save"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level parser and its subcommand parsers."""
    _load_engine()
    parser = FriendlyArgumentParser(
        prog="hydro-freq",
        description="Hydrological frequency analysis (Gumbel/GEV/Normal/LogNormal/Gamma)",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument(
        "--print-completion", choices=SHELLS,
        help="Print a shell completion script and exit",
    )
    parser.add_argument(
        "--install-completion", choices=SHELLS,
        help="Install shell completion and exit",
    )
    parser.add_argument(
        "--color", choices=COLOR_CHOICES, default="auto",
        help="Colour text output (auto only on a TTY; never in JSON or files)",
    )
    parser.add_argument(
        "--ascii", action="store_true",
        help="Use ASCII instead of box-drawing glyphs in text reports",
    )
    parser.add_argument(
        "--no-bars", action="store_false", dest="bars",
        help="Omit the proportional Size column from return-period tables",
    )
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND")

    analyze = subcommands.add_parser("analyze", help="Fit a distribution and report results")
    _add_io_flags(analyze)
    _add_analysis_flags(analyze)
    _add_plot_flags(analyze)

    compare = subcommands.add_parser("compare", help="Compare all distribution families")
    _add_io_flags(compare)
    _add_compare_flags(compare)

    hyfran = subcommands.add_parser("hyfran", help="Compare with the recorded HYFRAN result")
    hyfran.add_argument(
        "--reference", type=Path, default=DEFAULT_REFERENCE,
        help="Reference JSON file (default: bundled HYFRAN fixture)",
    )
    hyfran.add_argument(
        "-e", "--estimator", choices=sorted(ESTIMATORS), default="mle",
        help="Estimator used for the GEV fit",
    )
    hyfran.add_argument("-o", "--output", metavar="PATH", help="Write output to PATH")
    hyfran.add_argument("-j", "--json", action="store_true", help="Emit JSON")
    hyfran.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout")
    hyfran.add_argument(
        "-f", "--format", choices=("text", "json"), default="text",
        help="Output format",
    )

    project_parser = subcommands.add_parser("project", help="Work with saved projects")
    project_subs = project_parser.add_subparsers(
        dest="project_command", metavar="ACTION", required=True
    )
    run = project_subs.add_parser("run", help="Rerun a saved project")
    run.add_argument("path", help="Project JSON file")
    run.add_argument(
        "-V", "--verbose", action="store_true",
        help="Show the full technical text report instead of the polished summary",
    )
    run.add_argument("-o", "--output", metavar="PATH", help="Write output to PATH")
    run.add_argument("-j", "--json", action="store_true", help="Emit JSON")
    run.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout")
    run.add_argument(
        "-f", "--format", choices=FORMAT_CHOICES, default="text", help="Output format"
    )
    show = project_subs.add_parser("show", help="Show a project's metadata and fingerprint")
    show.add_argument("path", help="Project JSON file")
    show.add_argument("-j", "--json", action="store_true", help="Emit JSON")
    show.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout")

    plot = subcommands.add_parser("plot", help="Save a plot from a CSV or project")
    _add_io_flags(plot)
    _add_analysis_flags(plot, include_compare=False, include_diagnostics=False)
    _add_plot_flags(plot)

    select = subcommands.add_parser(
        "select", help="Report evidence for choosing a distribution"
    )
    _add_io_flags(select)
    _add_compare_flags(select)
    select.add_argument(
        "-n", "--bootstrap", type=int, default=None,
        help="Bootstrap replicates for GOF p-values (default: off; 100 minimum when given)",
    )
    select.add_argument("-s", "--seed", type=int, default=0, help="Random seed")
    select.add_argument(
        "-w", "--workers", type=int, default=1,
        help="CPU workers for the bootstrap path (default: 1; does not change results)",
    )
    select.add_argument(
        "--n-bins", type=int, default=None,
        help="Number of equal-probability chi-square bins (default: 10, or fewer for small samples)",
    )

    explain_parser = subcommands.add_parser(
        "explain", help="Explain a concept in plain language"
    )
    explain_parser.add_argument("term", nargs="?", help="Concept to explain")
    explain_parser.add_argument(
        "--list", action="store_true", help="List all available terms"
    )
    explain_parser.add_argument("-j", "--json", action="store_true", help="Emit JSON")
    _ALL_OPTIONS.clear()
    _ALL_ACTIONS.clear()
    _collect_options(parser)
    return parser


def completion_script(shell: str) -> str:
    """Generate a native completion script for ``bash``, ``zsh`` or ``fish``.

    The scripts are rendered from :mod:`hydro_freq.completion`, whose tree is
    built from the same choice lists the parsers use.  Generating a script is
    a one-off installation step, so the lazy engine load there is not on a hot
    path.
    """
    from hydro_freq.completion import render

    return render(shell)


def _extract_globals(
    raw: list[str],
) -> tuple[list[str], GlobalSettings, str | None, str | None]:
    """Remove global flags and return (rest, settings, print, install)."""
    rest: list[str] = []
    color = "auto"
    ascii_only = False
    bars = True
    completion = None
    install = None
    index = 0
    while index < len(raw):
        token = raw[index]
        if token.startswith("--color="):
            color = token.split("=", 1)[1]
        elif token == "--color":
            index += 1
            if index >= len(raw):
                _fail_usage("--color requires a value")
            color = raw[index]
        elif token == "--ascii":
            ascii_only = True
        elif token == "--no-bars":
            bars = False
        elif token.startswith("--print-completion="):
            completion = token.split("=", 1)[1]
        elif token == "--print-completion":
            index += 1
            if index >= len(raw):
                _fail_usage("--print-completion requires a value")
            completion = raw[index]
        elif token.startswith("--install-completion="):
            install = token.split("=", 1)[1]
        elif token == "--install-completion":
            index += 1
            if index >= len(raw):
                _fail_usage("--install-completion requires a value")
            install = raw[index]
        elif token == "--version":
            print(VERSION)
            raise SystemExit(0)
        else:
            rest.append(token)
        index += 1
    if color not in COLOR_CHOICES:
        _fail_usage(
            f"invalid --color '{color}' (choose from {', '.join(COLOR_CHOICES)})"
        )
    for name, value in (
        ("--print-completion", completion),
        ("--install-completion", install),
    ):
        if value is not None and value not in SHELLS:
            _fail_usage(
                f"invalid {name} '{value}' (choose from {', '.join(SHELLS)})"
            )
    return rest, GlobalSettings(color=color, ascii_only=ascii_only, bars=bars), completion, install


def _resolve_command(rest: list[str]) -> tuple[str, list[str]]:
    """Map argv to a subcommand, keeping the old single-command form valid."""
    if rest and rest[0] in SUBCOMMANDS:
        return rest[0], rest[1:]
    if rest:
        token = rest[0]
        if not token.startswith("-") and "." not in token:
            close = difflib.get_close_matches(token, SUBCOMMANDS, n=1, cutoff=0.8)
            if close:
                _fail_usage(f"unknown command '{token}' (did you mean '{close[0]}'?)")
    if any(not token.startswith("-") for token in rest):
        return "analyze", rest
    return "", rest


def _source(path: str) -> Any:
    return io.StringIO(sys.stdin.read()) if path == "-" else path


def _config(args: argparse.Namespace, *, compare: bool = False) -> AnalysisConfig:
    return AnalysisConfig(
        family=getattr(args, "distribution", "gumbel"),
        estimator=args.estimator,
        return_periods=(
            tuple(args.return_periods)
            if getattr(args, "return_periods", None)
            else (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
        ),
        plotting_position=getattr(args, "plotting_position", None),
        confidence_level=getattr(args, "confidence_level", 0.95),
        n_bootstrap=getattr(args, "bootstrap", 1000),
        random_state=getattr(args, "seed", 0),
        diagnostics=getattr(args, "diagnostics", False),
        intervals=getattr(args, "intervals", False),
        compare=compare or getattr(args, "compare", False),
        n_bins=getattr(args, "n_bins", None),
    )


def _check_project_options(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    tokens: Sequence[str],
    command: str,
) -> None:
    """Reject input and analysis options when replaying a saved project."""
    if not getattr(args, "project", None):
        return
    forbidden: set[str] = set()
    if getattr(args, "csv", None) is not None:
        forbidden.add("CSV path")
    if getattr(args, "save_project", None):
        forbidden.add("--save-project")
    allowed = {
        "-j", "--json", "-q", "--quiet", "-o", "--output",
        "-f", "--format", "-P", "--project", "-V", "--verbose", "--explain",
    }
    if command in ("analyze", "plot"):
        allowed.update({"-p", "--plot", "--plot-kind"})
    for token in tokens:
        if not token.startswith("-"):
            continue
        key = token.split("=", 1)[0]
        if key not in allowed:
            forbidden.add(key)
    if forbidden:
        parser.error(
            "with --project, analysis options are not allowed: "
            + ", ".join(sorted(forbidden))
        )


def _project_from_csv(args: argparse.Namespace, *, compare: bool = False) -> Project:
    source = _source(args.csv)
    if args.year_column:
        dataset = load_dataset_csv(
            source,
            year_column=args.year_column,
            value_column=args.value_column,
            inclusion_column=args.inclusion_column,
            active_marker=args.active_marker,
            inactive_marker=args.inactive_marker,
            name=args.name,
            units=args.units,
            period=args.period,
            source=args.source,
        )
    else:
        data: AMSData = load_ams_csv(
            source,
            value_column=args.value_column,
            inclusion_column=args.inclusion_column,
            active_marker=args.active_marker,
            inactive_marker=args.inactive_marker,
            name=args.name,
            units=args.units,
            period=args.period,
            source=args.source,
        )
        dataset = HydrologicalDataset.from_ams_data(data)
    project = Project(dataset=dataset, config=_config(args, compare=compare))
    if getattr(args, "save_project", None):
        save_project(project, args.save_project)
    return project


def _style_for_sink(settings: GlobalSettings, args: argparse.Namespace | None = None) -> Style:
    """Choose colour from the destination, never from --color alone.

    This is the only place in the codebase that calls ``isatty()``.  A file
    destination is never a TTY, even with ``--color always``.
    """
    output = getattr(args, "output", None) if args is not None else None
    tty = False if output else sys.stdout.isatty()
    encoding = "utf-8" if output else (sys.stdout.encoding or "")
    # A file is never a colour sink: --color always must not override it.
    color = "never" if output else settings.color
    return choose_style(
        color,
        tty=tty,
        encoding=encoding,
        ascii_only=settings.ascii_only,
    )


def _text_width() -> int:
    return clamp_width(min(shutil.get_terminal_size((80, 24)).columns, 80))


EXPLANATIONS = (
    ("Distribution:", "  Note: loc is the location (HYFRAN u), scale is spread (HYFRAN alpha)."),
    ("Distribution ", "  Note: loc is the location (HYFRAN u), scale is spread (HYFRAN alpha)."),
    ("PARAMETERS", "  Note: loc is the location (HYFRAN u), scale is spread (HYFRAN alpha)."),
    ("Return periods:", "  Note: q = 1 - 1/T; a 100-year event has a 1% exceedance chance per year."),
    ("RETURN PERIODS", "  Note: q = 1 - 1/T; a 100-year event has a 1% chance per year."),
    ("Goodness of fit", "  Note: p-values come from simulating and refitting the same model."),
    ("GOODNESS OF FIT", "  Note: p-values come from simulating and refitting the same model."),
    ("Quantile intervals", "  Note: these are bootstrap percentile intervals, not HYFRAN intervals."),
    ("UNCERTAINTY", "  Note: these are bootstrap percentile intervals, not HYFRAN intervals."),
    ("Warnings:", "  Note: warnings record conventions that affect interpretation."),
    ("NOTES", "  Note: warnings record conventions that affect interpretation."),
)


def _with_explanations(text: str, style: Style | None = None) -> str:
    """Insert notes after known labels, including already-styled sections."""
    role = style if style is not None else Style.plain()
    result: list[str] = []
    for line in text.splitlines():
        result.append(line)
        label = visible(line).lstrip()
        for marker, note in EXPLANATIONS:
            if label.startswith(marker):
                result.append(note)
                break
    return "\n".join(result)


def _payload(result: Any) -> dict[str, Any]:
    payload = report_to_dict(result.report)
    payload["project"] = {
        "fingerprint": result.fingerprint,
        "schema_version": result.project.schema_version,
        "engine_version": result.project.engine_version,
        "config": result.project.config.to_dict(),
    }
    return payload


def _render(
    result: Any,
    args: argparse.Namespace,
    *,
    style: Style,
    width: int,
    bars: bool,
) -> str:
    fmt = getattr(args, "format", "text")
    if args.json:
        fmt = "json"
    if fmt == "json":
        return json.dumps(_payload(result), indent=2, sort_keys=True)
    if fmt == "csv":
        return result.report.return_periods.to_csv(index=False).rstrip("\n")
    if getattr(args, "verbose", False):
        # The technical view stays plain by design; only its content matters.
        text = format_report_text(result.report) + f"\nFingerprint: {result.fingerprint}"
    else:
        text = format_report_polished(
            result.report,
            result.fingerprint,
            style=style,
            width=width,
            bars=bars,
        )
    if getattr(args, "explain", False):
        text = _with_explanations(text, style)
    return text


def _emit(text: str, args: argparse.Namespace) -> None:
    output = getattr(args, "output", None)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    elif not getattr(args, "quiet", False):
        print(text)


def _make_plot(values: Any, fit: Any, intervals: Any, args: argparse.Namespace, estimator: str) -> None:
    if not getattr(args, "plot", None):
        return
    # Matplotlib is only needed for plotting; importing it at startup would add
    # roughly half a second to every command, including --version and --help.
    from hydro_freq.plots import (
        plot_distribution_comparison,
        plot_frequency_curve,
        plot_qq,
        plot_return_period_curve,
        save_plot,
    )

    if args.plot_kind == "frequency":
        axes = plot_frequency_curve(
            values, fit, plotting_position=getattr(args, "plotting_position", None) or "weibull",
            return_periods=getattr(args, "return_periods", None), intervals=intervals,
        )
    elif args.plot_kind == "return-period":
        axes = plot_return_period_curve(
            fit, getattr(args, "return_periods", None), intervals=intervals
        )
    elif args.plot_kind == "comparison":
        axes = plot_distribution_comparison(
            values, estimator=estimator, return_periods=getattr(args, "return_periods", None)
        )
    else:
        axes = plot_qq(values, fit)
    save_plot(axes, args.plot)


_EXPLAIN_HELP = """usage: hydro-freq explain [-h] [--list] [-j] [term]

Explain one Hydro-Freq concept in plain language.

positional arguments:
  term        Concept to explain (aliases such as u, alpha, k and T are accepted)

options:
  -h, --help  show this help message and exit
  --list      list all available terms
  -j, --json  emit a JSON object instead of text
"""


def _explain_main(argv: Sequence[str], style: Style | None = None) -> int:
    """Render a plain-language explanation without importing the engine."""
    role = style if style is not None else Style.plain()
    parser = FriendlyArgumentParser(
        prog="hydro-freq explain", add_help=False,
        description="Explain one Hydro-Freq concept in plain language.",
    )
    parser.add_argument("term", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("-j", "--json", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args(list(argv))
    if args.help:
        print(_EXPLAIN_HELP)
        return 0

    if args.list or args.term is None:
        if args.json:
            payload = {
                "terms": [
                    {"term": entry.term, "title": entry.title, "one_line": entry.one_line}
                    for entry in all_terms()
                ]
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(format_index(style=role))
        return 0

    entry = lookup(args.term)
    if entry is None:
        message = f"error: unknown term '{args.term}'"
        suggestion = suggest(args.term)
        if suggestion:
            message += f" (did you mean '{suggestion}'?)"
        print(f"hydro-freq: {message}", file=sys.stderr)
        print("Try 'hydro-freq explain --list' for the term list.", file=sys.stderr)
        return 1

    if args.json:
        payload: dict[str, object] = entry.to_dict()
        if entry.term == "decisions":
            payload["decisions"] = [item.to_dict() for item in all_decisions()]
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if entry.term == "decisions":
        print(format_decisions())
    elif entry.term == "hyfran":
        print(format_term(entry, style=role))
        print()
        print(format_decisions(hyfran_decisions()))
    else:
        print(format_term(entry, style=role))
    return 0


def _fast_explain_args(raw: list[str]) -> tuple[list[str], GlobalSettings] | None:
    """Return explain tokens and global settings, skipping the engine if possible."""
    rest, settings, completion, install = _extract_globals(raw)
    if completion or install:
        return None
    if rest and rest[0] == "explain":
        return list(rest[1:]), settings
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return 0 success, 1 data/runtime error (2 for usage)."""
    raw = list(argv) if argv is not None else sys.argv[1:]
    explain_args = _fast_explain_args(raw)
    if explain_args is not None:
        tokens, settings = explain_args
        return _explain_main(tokens, _style_for_sink(settings))
    parser = build_parser()
    try:
        rest, settings, completion, install = _extract_globals(raw)
        if completion:
            print(completion_script(completion))
            return 0
        if install:
            from hydro_freq.completion import install as install_completion

            for line in install_completion(install):
                print(line)
            return 0
        command, tokens = _resolve_command(rest)
        if not command:
            parser.print_help()
            return 0
        args = parser.parse_args([command, *tokens])
        style = _style_for_sink(settings, args)
        width = _text_width()
        if command in ("analyze", "compare", "plot", "select") and args.csv is None and args.project is None:
            parser.error("provide a CSV path, '-' for stdin, or --project")
        if command in ("analyze", "compare", "plot", "select"):
            _check_project_options(parser, args, tokens, command)
        if getattr(args, "plot", None) == "-" and (
            getattr(args, "json", False)
            or getattr(args, "format", "text") != "text"
            or getattr(args, "output", None)
        ):
            parser.error("-p - writes only the image; remove -j, --format or --output")

        if command == "explain":
            tokens_out: list[str] = []
            if args.list:
                tokens_out.append("--list")
            if args.json:
                tokens_out.append("-j")
            if args.term:
                tokens_out.append(args.term)
            return _explain_main(tokens_out, style)

        if command == "hyfran":
            try:
                reference = json.loads(
                    args.reference.read_text(encoding="utf-8")
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed HYFRAN reference JSON: {exc}"
                ) from exc
            if not isinstance(reference, dict):
                raise ValueError("HYFRAN reference must be a JSON object.")
            result = compare_hyfran_reference(reference, estimator=args.estimator)
            text = (
                json.dumps(result, indent=2)
                if args.json or args.format == "json"
                else format_comparison(result, style=style, width=width)
            )
            _emit(text, args)
            return 0

        if command == "select":
            if args.project:
                project = load_project(args.project)
                values = project.dataset.values
                estimator = project.config.estimator
                periods: Sequence[float] | None = project.config.return_periods
                replicates = project.config.n_bootstrap
                seed = project.config.random_state
                bins = project.config.n_bins
            else:
                project = _project_from_csv(args)
                values = project.dataset.values
                estimator = args.estimator
                periods = args.return_periods
                replicates = args.bootstrap
                seed = args.seed
                bins = args.n_bins
            selection = model_selection_report(
                values,
                estimator=estimator,
                n_bootstrap=replicates,
                random_state=seed,
                return_periods=periods,
                n_bins=bins,
                name=project.dataset.name,
                units=project.dataset.units,
                workers=args.workers,
            )
            if args.json:
                text = json.dumps(selection.to_dict(), indent=2, sort_keys=True)
            elif args.format == "csv":
                text = selection.rows.to_csv(index=False).rstrip("\n")
            elif getattr(args, "verbose", False):
                text = format_selection(selection)
            else:
                text = format_selection_polished(
                    selection, project.fingerprint(), style=style, width=width
                )
            _emit(text, args)
            return 0

        if command == "project":
            if args.project_command == "show":
                project = load_project(args.path)
                if args.json:
                    payload = project.to_dict()
                    payload["fingerprint"] = project.fingerprint()
                    text = json.dumps(payload, indent=2, sort_keys=True)
                else:
                    lines = [
                        f"Dataset: {project.dataset.name} "
                        f"(n={project.dataset.active_count})",
                        f"Config: {project.config.to_dict()}",
                        f"Fingerprint: {project.fingerprint()}",
                    ]
                    if project.notes:
                        lines.append("Notes:")
                        lines.extend(f"  - {note}" for note in project.notes)
                    text = "\n".join(lines)
                _emit(text, args)
                return 0
            project = load_project(args.path)
            result = run_project(project)
            _emit(
                _render(result, args, style=style, width=width, bars=settings.bars),
                args,
            )
            return 0

        if args.project:
            project = load_project(args.project)
        else:
            project = _project_from_csv(args, compare=(command == "compare"))

        result = run_project(project)
        _make_plot(project.dataset.values, result.fit, result.intervals, args, project.config.estimator)
        if getattr(args, "plot", None) == "-":
            return 0
        _emit(
            _render(result, args, style=style, width=width, bars=settings.bars),
            args,
        )
        return 0
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # last-resort guard: never show a raw traceback
        if os.environ.get("HYDRO_FREQ_DEBUG"):
            raise
        print(f"error: unexpected failure: {exc}", file=sys.stderr)
        print("Set HYDRO_FREQ_DEBUG=1 for a full traceback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
