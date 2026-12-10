"""Unix-style command-line interface for Hydro-Freq.

Conventions: stdout carries data only, stderr carries diagnostics, exit 0 means
success, 1 means a data/runtime error and 2 means a usage error.  The original
single-command form is kept as an alias for ``analyze``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from hydro_freq import distributions
from hydro_freq.compare import DEFAULT_REFERENCE, compare_hyfran_reference, format_comparison
from hydro_freq.data import AMSData, load_ams_csv
from hydro_freq.estimation import ESTIMATORS
from hydro_freq.plotting_positions import PLOTTING_POSITION_FORMULAS
from hydro_freq.plots import (
    plot_distribution_comparison,
    plot_frequency_curve,
    plot_qq,
    plot_return_period_curve,
    save_plot,
)
from hydro_freq.project import (
    AnalysisConfig,
    HydrologicalDataset,
    Project,
    load_dataset_csv,
    load_project,
    run_project,
    save_project,
)
from hydro_freq.report import (
    format_report_polished,
    format_report_text,
    report_to_dict,
)
from hydro_freq.selection import (
    format_selection,
    format_selection_polished,
    model_selection_report,
)

VERSION = "hydro-freq 0.1.0"
SUBCOMMANDS = ("analyze", "compare", "hyfran", "project", "plot", "select")
COLOR_CHOICES = ("auto", "always", "never")
FORMAT_CHOICES = ("text", "json", "csv")
PLOT_KINDS = ("frequency", "return-period", "comparison", "qq")

EXAMPLES = """examples:
  hydro-freq analyze data.csv -c flow -d gev -e mle -T 10 100 -j
  hydro-freq compare data.csv -c flow -e mle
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
    parser.add_argument("-p", "--plot", metavar="PATH", help="Save a plot to PATH")
    parser.add_argument(
        "--plot-kind", choices=PLOT_KINDS, default="frequency", help="Which plot to save"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level parser and its subcommand parsers."""
    parser = argparse.ArgumentParser(
        prog="hydro-freq",
        description="Hydrological frequency analysis (Gumbel/GEV/Normal/LogNormal/Gamma)",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument(
        "--print-completion", choices=("bash", "zsh", "fish"),
        help="Print a shell completion script and exit",
    )
    parser.add_argument(
        "--color", choices=COLOR_CHOICES, default="auto",
        help="Colour text output (auto only on a TTY; never in JSON)",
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
    project_subs = project_parser.add_subparsers(dest="project_command", metavar="ACTION")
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
        "-n", "--bootstrap", type=int, default=1000, help="Bootstrap replicates"
    )
    select.add_argument("-s", "--seed", type=int, default=0, help="Random seed")
    select.add_argument(
        "--n-bins", type=int, default=None,
        help="Number of equal-probability chi-square bins (default: 10, or fewer for small samples)",
    )
    return parser


def completion_script(shell: str) -> str:
    """Generate a small completion script from the parser's choices."""
    subs = " ".join(SUBCOMMANDS)
    families = " ".join(distributions.available_families())
    estimators = " ".join(sorted(ESTIMATORS))
    if shell == "bash":
        return (
            "_hydro_freq() {\n"
            "  local cur=${COMP_WORDS[COMP_CWORD]}\n"
            f"  local subs='{subs}' fam='{families}' est='{estimators}'\n"
            "  case $COMP_CWORD in\n"
            "    1) COMPREPLY=($(compgen -W \"$subs --help --version --color --print-completion\" -- \"$cur\")) ;;\n"
            "    *) COMPREPLY=($(compgen -W \"$fam $est --value-column --return-periods --bootstrap --seed --n-bins --project --save-project --output --json --format --plot --plot-kind\" -- \"$cur\")) ;;\n"
            "  esac\n"
            "}\ncomplete -F _hydro_freq hydro-freq\n"
        )
    if shell == "zsh":
        return (
            "#compdef hydro-freq\n"
            f"_arguments '1:command:({subs})' "
            f"'*:option:(--value-column --return-periods --bootstrap --seed --n-bins --project "
            "--save-project --output --json --format --plot --plot-kind)'\n"
        )
    return (
        "complete -c hydro-freq -f\n"
        f"complete -c hydro-freq -n '__fish_use_subcommand' -a '{subs}'\n"
        f"complete -c hydro-freq -n '__fish_seen_subcommand_from analyze compare plot' -a '{families}'\n"
        f"complete -c hydro-freq -n '__fish_seen_subcommand_from analyze compare hyfran' -a '{estimators}'\n"
    )


def _extract_globals(raw: list[str]) -> tuple[list[str], str, str | None]:
    """Remove global flags from argv and return (rest, color, completion)."""
    rest: list[str] = []
    color = "auto"
    completion = None
    index = 0
    while index < len(raw):
        token = raw[index]
        if token.startswith("--color="):
            color = token.split("=", 1)[1]
        elif token == "--color":
            index += 1
            if index >= len(raw):
                raise ValueError("--color requires a value")
            color = raw[index]
        elif token.startswith("--print-completion="):
            completion = token.split("=", 1)[1]
        elif token == "--print-completion":
            index += 1
            if index >= len(raw):
                raise ValueError("--print-completion requires a value")
            completion = raw[index]
        elif token == "--version":
            print(VERSION)
            raise SystemExit(0)
        else:
            rest.append(token)
        index += 1
    if color not in COLOR_CHOICES:
        raise ValueError(f"invalid --color {color!r}")
    if completion is not None and completion not in ("bash", "zsh", "fish"):
        raise ValueError(f"invalid --print-completion {completion!r}")
    return rest, color, completion


def _resolve_command(rest: list[str]) -> tuple[str, list[str]]:
    """Map argv to a subcommand, keeping the old single-command form valid."""
    if rest and rest[0] in SUBCOMMANDS:
        return rest[0], rest[1:]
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


def _color_enabled(setting: str) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if setting == "always":
        return True
    if setting == "never":
        return False
    return sys.stdout.isatty()


def _colorize(text: str) -> str:
    headers = (
        "HYDRO-FREQ", "Dataset:", "Dataset ", "Distribution:", "Distribution ",
        "Estimator:", "Estimator ", "loc:", "Return periods:", "PARAMETERS",
        "RETURN PERIODS", "GOODNESS OF FIT", "UNCERTAINTY", "MODEL COMPARISON",
        "PLOTTING POSITIONS", "NOTES", "Methodology:", "Goodness of fit",
        "Quantile intervals", "Distribution comparison", "Warnings:",
        "Fingerprint:", "Analysis fingerprint:",
    )
    lines = []
    for line in text.splitlines():
        if line.startswith(headers):
            lines.append(f"\033[1m{line}\033[0m")
        elif line.lstrip().startswith("- "):
            lines.append(f"\033[33m{line}\033[0m")
        else:
            lines.append(line)
    return "\n".join(lines)


EXPLANATIONS = (
    ("Distribution:", "  Note: loc is the location (HYFRAN u), scale is spread (HYFRAN alpha)."),
    ("Distribution ", "  Note: loc is the location (HYFRAN u), scale is spread (HYFRAN alpha)."),
    ("Return periods:", "  Note: q = 1 - 1/T; a 100-year event has a 1% exceedance chance per year."),
    ("RETURN PERIODS", "  Note: q = 1 - 1/T; a 100-year event has a 1% chance per year."),
    ("Goodness of fit", "  Note: p-values come from simulating and refitting the same model."),
    ("GOODNESS OF FIT", "  Note: p-values come from simulating and refitting the same model."),
    ("Quantile intervals", "  Note: these are bootstrap percentile intervals, not HYFRAN intervals."),
    ("UNCERTAINTY", "  Note: these are bootstrap percentile intervals, not HYFRAN intervals."),
    ("Warnings:", "  Note: warnings record conventions that affect interpretation."),
    ("NOTES", "  Note: warnings record conventions that affect interpretation."),
)


def _with_explanations(text: str) -> str:
    lines = text.splitlines()
    result: list[str] = []
    for line in lines:
        result.append(line)
        for marker, note in EXPLANATIONS:
            if line.startswith(marker):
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


def _render(result: Any, args: argparse.Namespace, color: str) -> str:
    fmt = getattr(args, "format", "text")
    if args.json:
        fmt = "json"
    if fmt == "json":
        return json.dumps(_payload(result), indent=2, sort_keys=True)
    if fmt == "csv":
        return result.report.return_periods.to_csv(index=False).rstrip("\n")
    if getattr(args, "verbose", False):
        text = format_report_text(result.report) + f"\nFingerprint: {result.fingerprint}"
    else:
        text = format_report_polished(result.report, result.fingerprint)
    if getattr(args, "explain", False):
        text = _with_explanations(text)
    if _color_enabled(color):
        text = _colorize(text)
    return text


def _emit(text: str, args: argparse.Namespace) -> None:
    if getattr(args, "quiet", False):
        return
    output = getattr(args, "output", None)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _make_plot(values: Any, fit: Any, intervals: Any, args: argparse.Namespace, estimator: str) -> None:
    if not getattr(args, "plot", None):
        return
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return 0 success, 1 data/runtime error (2 for usage)."""
    parser = build_parser()
    raw = list(argv) if argv is not None else sys.argv[1:]
    try:
        rest, color, completion = _extract_globals(raw)
        if completion:
            print(completion_script(completion))
            return 0
        command, tokens = _resolve_command(rest)
        if not command:
            parser.print_help()
            return 0
        args = parser.parse_args([command, *tokens])
        if command in ("analyze", "compare", "plot", "select") and args.csv is None and args.project is None:
            parser.error("provide a CSV path, '-' for stdin, or --project")

        if command == "hyfran":
            reference = json.loads(args.reference.read_text(encoding="utf-8"))
            result = compare_hyfran_reference(reference, estimator=args.estimator)
            text = json.dumps(result, indent=2) if args.json or args.format == "json" else format_comparison(result)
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
            )
            if args.json:
                text = json.dumps(selection.to_dict(), indent=2, sort_keys=True)
            elif args.format == "csv":
                text = selection.rows.to_csv(index=False).rstrip("\n")
            elif getattr(args, "verbose", False):
                text = format_selection(selection)
            else:
                text = format_selection_polished(selection, project.fingerprint())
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
                    text = (
                        f"Dataset: {project.dataset.name} "
                        f"(n={project.dataset.active_count})\n"
                        f"Config: {project.config.to_dict()}\n"
                        f"Fingerprint: {project.fingerprint()}"
                    )
                _emit(text, args)
                return 0
            project = load_project(args.path)
            result = run_project(project)
            _emit(_render(result, args, color), args)
            return 0

        if args.project:
            forbidden = {
                token.split("=", 1)[0]
                for token in tokens
                if token.startswith("-")
                and token.split("=", 1)[0] not in {
                    "-j", "--json", "-q", "--quiet", "-o", "--output",
                    "-f", "--format", "--color", "-P", "--project",
                    "-V", "--verbose", "--explain",
                }
            }
            if forbidden:
                parser.error("with --project, analysis options are not allowed: " + ", ".join(sorted(forbidden)))
            project = load_project(args.project)
        else:
            project = _project_from_csv(args, compare=(command == "compare"))

        result = run_project(project)
        _make_plot(project.dataset.values, result.fit, result.intervals, args, project.config.estimator)
        _emit(_render(result, args, color), args)
        return 0
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
