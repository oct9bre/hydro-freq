"""Shell completion for the ``hydro-freq`` command-line interface.

The tree in :func:`build_completion_spec` is the single source used to render
native scripts for bash, zsh and fish.  Finite value lists come from the same
modules the CLI uses to build its parsers, so a new distribution family,
estimator or explanation term appears in completion without editing this file.

:func:`hydro_freq.cli.completion_script` renders these scripts for
``hydro-freq --print-completion SHELL``.  The generators are deterministic,
which makes the scripts safe to compare in tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SHELLS = ("bash", "zsh", "fish")
"""Shells with a generated completion script."""

KINDS = ("flag", "choice", "text", "path", "number")
"""How a token is completed: nothing, finite values, free text, a path, a number."""

HELP = "show this help message and exit"


@dataclass(frozen=True)
class Option:
    """A command-line option and the kind of value it takes."""

    flags: tuple[str, ...]
    kind: str
    help: str = ""
    values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown completion kind {self.kind!r}")
        if self.kind == "choice" and not self.values:
            raise ValueError(f"choice option {self.flags[0]} has no values")


@dataclass(frozen=True)
class Argument:
    """A positional argument and the kind of value it takes."""

    name: str
    kind: str
    values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown completion kind {self.kind!r}")
        if self.kind == "choice" and not self.values:
            raise ValueError(f"choice argument {self.name} has no values")


@dataclass(frozen=True)
class Command:
    """One command in the completion tree."""

    name: str
    title: str = ""
    options: tuple[Option, ...] = ()
    arguments: tuple[Argument, ...] = ()
    subcommands: tuple[Command, ...] = ()


def flag(flags: str, help: str) -> Option:
    """Build an option that takes no value, e.g. ``'-j/--json'``."""
    return Option(tuple(split_flags(flags)), "flag", help)


def choice(flags: str, help: str, values: tuple[str, ...]) -> Option:
    """Build an option whose value must be one of ``values``."""
    return Option(tuple(split_flags(flags)), "choice", help, values)


def free_text(flags: str, help: str) -> Option:
    """Build an option whose value is free text (a column name, say)."""
    return Option(tuple(split_flags(flags)), "text", help)


def valued(flags: str, help: str, kind: str) -> Option:
    """Build an option whose value is a path or a number."""
    return Option(tuple(split_flags(flags)), kind, help)


def split_flags(flags: str) -> list[str]:
    """Split ``'-s/--long'`` into its individual option strings."""
    return [part.strip() for part in flags.split("/") if part.strip()]


def walk(
    command: Command, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Command]]:
    """Yield ``(path, command)``; the root command has an empty path."""
    path = prefix if command.name == "hydro-freq" else (*prefix, command.name)
    yield path, command
    for child in command.subcommands:
        yield from walk(child, path)


@dataclass(frozen=True)
class Context:
    """Everything a shell needs to complete one command position."""

    options: tuple[str, ...]
    labels: tuple[tuple[str, str], ...]
    value_options: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...]
    subcommands: tuple[str, ...]
    positional_values: tuple[str, ...]
    path_positional: bool = False

    @property
    def all_value_flags(self) -> tuple[str, ...]:
        return tuple(
            name for flags, _, _kind in self.value_options for name in flags
        )


def context(path: tuple[str, ...], command: Command) -> Context:
    """Derive one :class:`Context` from a command node."""
    options: list[str] = []
    labels: list[tuple[str, str]] = []
    value_options: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for opt in command.options:
        options.extend(opt.flags)
        if opt.help:
            labels.extend((name, opt.help) for name in opt.flags)
        if opt.kind != "flag":
            value_options.append((opt.flags, opt.values, opt.kind))
    positional_values: tuple[str, ...] = ()
    path_positional = False
    if command.arguments:
        first = command.arguments[0]
        if first.kind == "choice":
            positional_values = first.values
        elif first.kind == "path":
            path_positional = True
    return Context(
        options=tuple(sorted(set(options))),
        labels=tuple(labels),
        value_options=tuple(value_options),
        subcommands=tuple(sub.name for sub in command.subcommands),
        positional_values=positional_values,
        path_positional=path_positional,
    )


def build_completion_spec() -> Command:
    """Build the completion tree from the CLI's own choice lists.

    The numerical families, estimators, plotting positions and explanation
    terms are imported lazily so that help and explanations stay fast.
    Generating a completion script is a one-off installation step, so loading
    them here is not on a hot path.
    """
    from hydro_freq import distributions
    from hydro_freq.cli import COLOR_CHOICES, FORMAT_CHOICES, PLOT_KINDS
    from hydro_freq.estimation import ESTIMATORS
    from hydro_freq.explanations import all_terms
    from hydro_freq.plotting_positions import PLOTTING_POSITION_FORMULAS

    families = tuple(sorted(distributions.available_families()))
    estimators = tuple(sorted(ESTIMATORS))
    positions = tuple(sorted(PLOTTING_POSITION_FORMULAS))
    terms = tuple(entry.term for entry in all_terms())
    formats = tuple(FORMAT_CHOICES)
    hyfran_formats = ("text", "json")
    colors = tuple(COLOR_CHOICES)
    shells = SHELLS
    kinds = tuple(PLOT_KINDS)

    help_option = flag("-h/--help", HELP)
    json_option = flag("-j/--json", "Emit JSON")
    quiet_option = flag("-q/--quiet", "Suppress stdout")
    output_option = valued("-o/--output", "Write output to PATH", "path")

    common_io = (
        free_text("-c/--value-column", "Value column label"),
        free_text("--year-column", "Column containing calendar years"),
        free_text("--inclusion-column", "Column marking active rows"),
        free_text("--active-marker", "Explicit active token"),
        free_text("--inactive-marker", "Explicit inactive token"),
        free_text("--name", "Dataset name"),
        free_text("--units", "Dataset units"),
        free_text("--period", "Dataset period"),
        free_text("--source", "Dataset source"),
        valued("-P/--project", "Run a saved project", "path"),
        valued("-S/--save-project", "Save project to PATH", "path"),
        output_option,
        json_option,
        quiet_option,
        choice("-f/--format", "Output format", formats),
        flag("--explain", "Add plain-language notes to text output"),
        flag("-V/--verbose", "Show the full technical report"),
        help_option,
    )
    compare_flags = (
        choice("-e/--estimator", "Estimator for every family", estimators),
        valued("-T/--return-periods", "Return periods in years", "number"),
        help_option,
    )
    csv = Argument("csv", "path")

    def analysis_flags(*, compare: bool, diagnostics: bool) -> tuple[Option, ...]:
        flags: list[Option] = [
            choice("-d/--distribution", "Distribution family", families),
            choice("-e/--estimator", "Parameter estimator", estimators),
            valued("-T/--return-periods", "Return periods in years", "number"),
            choice("--plotting-position", "Empirical plotting positions", positions),
        ]
        if diagnostics:
            flags.extend(
                [
                    flag("--diagnostics", "Include goodness-of-fit p-values"),
                    valued("--n-bins", "Number of chi-square bins", "number"),
                ]
            )
        flags.append(flag("--intervals", "Include bootstrap intervals"))
        if compare:
            flags.append(flag("--compare", "Compare all distribution families"))
        flags.extend(
            [
                valued("-n/--bootstrap", "Bootstrap replicates", "number"),
                valued("-s/--seed", "Random seed", "number"),
                valued("--confidence-level", "Confidence level", "number"),
            ]
        )
        return tuple(flags)

    plot_flags = (
        valued("-p/--plot", "Save a plot to PATH", "path"),
        choice("--plot-kind", "Which plot to save", kinds),
    )

    analyze = Command(
        "analyze",
        "Fit a distribution and report results",
        arguments=(csv,),
        options=(*common_io, *analysis_flags(compare=True, diagnostics=True), *plot_flags),
    )
    compare = Command(
        "compare",
        "Compare all distribution families",
        arguments=(csv,),
        options=(*common_io, *compare_flags),
    )
    hyfran = Command(
        "hyfran",
        "Compare with the recorded HYFRAN result",
        options=(
            valued("--reference", "Reference JSON file", "path"),
            choice("-e/--estimator", "Estimator for the GEV fit", estimators),
            output_option,
            json_option,
            quiet_option,
            choice("-f/--format", "Output format", hyfran_formats),
            help_option,
        ),
    )
    run = Command(
        "run",
        "Rerun a saved project",
        arguments=(Argument("path", "path"),),
        options=(
            flag("-V/--verbose", "Show the full technical report"),
            output_option,
            json_option,
            quiet_option,
            choice("-f/--format", "Output format", formats),
            help_option,
        ),
    )
    show = Command(
        "show",
        "Show a project's metadata and fingerprint",
        arguments=(Argument("path", "path"),),
        options=(json_option, quiet_option, help_option),
    )
    project = Command(
        "project",
        "Work with saved projects",
        options=(help_option,),
        subcommands=(run, show),
    )
    plot = Command(
        "plot",
        "Save a plot from a CSV or project",
        arguments=(csv,),
        options=(*common_io, *analysis_flags(compare=False, diagnostics=False), *plot_flags),
    )
    select = Command(
        "select",
        "Report evidence for choosing a distribution",
        arguments=(csv,),
        options=(
            *common_io,
            *compare_flags,
            valued("-n/--bootstrap", "Bootstrap replicates", "number"),
            valued("-s/--seed", "Random seed", "number"),
            valued("-w/--workers", "CPU workers for the bootstrap", "number"),
            valued("--n-bins", "Number of chi-square bins", "number"),
        ),
    )
    explain = Command(
        "explain",
        "Explain a concept in plain language",
        arguments=(Argument("term", "choice", terms),),
        options=(flag("--list", "List all available terms"), json_option, help_option),
    )
    return Command(
        "hydro-freq",
        "Hydrological frequency analysis",
        options=(
            flag("--version", "Show the version and exit"),
            choice("--print-completion", "Print a shell completion script", shells),
            choice("--install-completion", "Install shell completion and exit", shells),
            choice("--color", "Colour text output", colors),
            flag("--ascii", "Use ASCII glyphs in text reports"),
            flag("--no-bars", "Omit the Size column from return-period tables"),
            help_option,
        ),
        subcommands=(analyze, compare, hyfran, project, plot, select, explain),
    )


def words(values: tuple[str, ...] | list[str] | set[str]) -> str:
    """Render values as a deterministic, space-separated word list."""
    return " ".join(sorted(set(values)))


def sanitize(value: str) -> str:
    """Sanitise a help string for use inside completion descriptions."""
    allowed = "".join(
        char if (char.isalnum() or char in " ,.-/") else " " for char in value
    )
    return " ".join(allowed.split())


def _bash_arms(spec: Command) -> str:
    arms: list[str] = []
    for path, command in walk(spec):
        ctx = context(path, command)
        label = ":" if not path else ":".join(path if len(path) > 1 else (*path, ""))
        arms.append(f'    "{label}")\n')
        arms.append(f"      opts=({words(ctx.options)})\n")
        arms.append(f"      vopts=({words(ctx.all_value_flags)})\n")
        arms.append(f"      subs=({words(ctx.subcommands)})\n")
        arms.append(f"      vals=() posvals=({words(ctx.positional_values)})\n")
        arms.append(f"      pathpos={1 if ctx.path_positional else 0}\n")
        if ctx.value_options:
            arms.append('      case "$prev" in\n')
            for flags, values, kind in ctx.value_options:
                paths = 1 if kind == "path" else 0
                arms.append(
                    f"      {'|'.join(flags)}) vals=({words(values)}) pathval={paths} ;;\n"
                )
            arms.append("      esac\n")
        arms.append("      ;;\n")
    return "".join(arms)


def bash_script(spec: Command) -> str:
    """Render a bash completion function driven by ``spec``."""
    return (
        "_hydro_freq() {\n"
        "  local cur prev cmd sub w i pathpos pathval is_value\n"
        "  local -a opts vopts subs vals posvals\n"
        "  COMPREPLY=()\n"
        '  cur="${COMP_WORDS[COMP_CWORD]}"\n'
        '  prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
        '  cmd="" sub=""\n'
        "  i=1\n"
        "  while (( i < COMP_CWORD )); do\n"
        '    w="${COMP_WORDS[i]}"\n'
        '    case "$w" in\n'
        "      --color|--print-completion) ((i+=2)) ;;\n"
        "      --color=*|--print-completion=*) ((i++)) ;;\n"
        "      -*) ((i++)) ;;\n"
        "      *)\n"
        '        if [[ -z "$cmd" ]]; then cmd="$w"\n'
        '        elif [[ "$cmd" == project && -z "$sub" ]]; then sub="$w"\n'
        "        fi\n"
        "        ((i++)) ;;\n"
        "    esac\n"
        "  done\n"
        "  opts=() vopts=() subs=() vals=() posvals=() pathpos=0 pathval=0\n"
        '  case "$cmd:$sub" in\n'
        + _bash_arms(spec)
        + "  esac\n"
        "  is_value=0\n"
        '  for o in "${vopts[@]}"; do\n'
        '    [[ "$prev" == "$o" ]] && is_value=1\n'
        "  done\n"
        "  if (( is_value )); then\n"
        '    if (( ${#vals[@]} )); then\n'
        '      COMPREPLY=( $(compgen -W "${vals[*]}" -- "$cur") )\n'
        '    elif (( pathval )); then\n'
        '      COMPREPLY=( $(compgen -f -- "$cur") )\n'
        "    fi\n"
        "    return\n"
        "  fi\n"
        '  if [[ "$cur" == -* ]]; then\n'
        '    COMPREPLY=( $(compgen -W "${opts[*]}" -- "$cur") ); return\n'
        "  fi\n"
        '  if (( ${#subs[@]} )); then\n'
        '    COMPREPLY=( $(compgen -W "${subs[*]}" -- "$cur") ); return\n'
        "  fi\n"
        '  if (( ${#vals[@]} )); then\n'
        '    COMPREPLY=( $(compgen -W "${vals[*]}" -- "$cur") ); return\n'
        "  fi\n"
        '  if (( ${#posvals[@]} )); then\n'
        '    COMPREPLY=( $(compgen -W "${posvals[*]}" -- "$cur") ); return\n'
        "  fi\n"
        '  if (( pathpos )); then COMPREPLY=( $(compgen -f -- "$cur") ); fi\n'
        "}\n"
        "complete -F _hydro_freq hydro-freq\n"
    )


def _zsh_arms(spec: Command) -> str:
    arms: list[str] = []
    for path, command in walk(spec):
        ctx = context(path, command)
        label = ":" if not path else ":".join(path if len(path) > 1 else (*path, ""))
        arms.append(f'    "{label}")\n')
        arms.append("      opts=( ")
        arms.extend(f"'{name}:{sanitize(help)}' " for name, help in ctx.labels)
        arms.append(")\n")
        arms.append(f"      vopts=({words(ctx.all_value_flags)})\n")
        arms.append(f"      subs=({words(ctx.subcommands)})\n")
        arms.append(f"      vals=() posvals=({words(ctx.positional_values)})\n")
        arms.append(f"      pathpos={1 if ctx.path_positional else 0}\n")
        if ctx.value_options:
            arms.append('      case "$prev" in\n')
            for flags, values, kind in ctx.value_options:
                paths = 1 if kind == "path" else 0
                for name in flags:
                    arms.append(
                        f"      {name}) vals=({words(values)}) pathval={paths} ;;\n"
                    )
            arms.append("      esac\n")
        arms.append("      ;;\n")
    return "".join(arms)


def zsh_script(spec: Command) -> str:
    """Render a native zsh completion function driven by ``spec``."""
    return (
        "#compdef hydro-freq\n"
        "_hydro_freq() {\n"
        "  local cur prev cmd sub w i pathpos pathval is_value\n"
        "  local -a opts vopts subs vals posvals\n"
        '  cur="${words[CURRENT]}"\n'
        '  prev="${words[CURRENT-1]}"\n'
        '  cmd="" sub=""\n'
        "  i=2\n"
        "  while (( i < CURRENT )); do\n"
        '    w="${words[i]}"\n'
        '    case "$w" in\n'
        "      --color|--print-completion) ((i+=2)) ;;\n"
        "      --color=*|--print-completion=*) ((i++)) ;;\n"
        "      -*) ((i++)) ;;\n"
        "      *)\n"
        '        if [[ -z "$cmd" ]]; then cmd="$w"\n'
        '        elif [[ "$cmd" == project && -z "$sub" ]]; then sub="$w"\n'
        "        fi\n"
        "        ((i++)) ;;\n"
        "    esac\n"
        "  done\n"
        "  opts=() vopts=() subs=() vals=() posvals=() pathpos=0 pathval=0\n"
        '  case "$cmd:$sub" in\n'
        + _zsh_arms(spec)
        + "  esac\n"
        "  is_value=0\n"
        '  for o in "${vopts[@]}"; do\n'
        '    [[ "$prev" == "$o" ]] && is_value=1\n'
        "  done\n"
        "  if (( is_value )); then\n"
        '    if (( ${#vals} )); then _values "value" "${vals[@]}"\n'
        "    elif (( pathval )); then _files\n"
        "    fi\n"
        "    return\n"
        "  fi\n"
        '  if [[ "$cur" == -* ]]; then _describe "option" opts; return; fi\n'
        '  if (( ${#subs} )); then _describe "command" subs; return; fi\n'
        '  if (( ${#vals} )); then _values "value" "${vals[@]}"; return; fi\n'
        '  if (( ${#posvals} )); then _values "value" "${posvals[@]}"; return; fi\n'
        "  (( pathpos )) && _files\n"
        "}\n"
        "compdef _hydro_freq hydro-freq\n"
        # A file on fpath is autoloaded: zsh runs its body but does not call
        # the function it defines.  Sourcing the same file from a startup file
        # must not trigger completion, hence the guard.
        'if (( $+words && $+CURRENT )); then _hydro_freq "$@"; fi\n'
    )


def _fish_option(condition: str, opt: Option) -> str:
    prefix = f"-n '{condition}' " if condition else ""
    short = ""
    if opt.flags and len(opt.flags[0]) == 2 and opt.flags[0].startswith("-"):
        short = f"-s '{opt.flags[0][1]}' "
    long_flags = [name for name in opt.flags if name.startswith("--")]
    long = f"-l '{long_flags[0][2:]}' " if long_flags else ""
    required = "-r " if opt.kind != "flag" else ""
    if opt.kind == "choice":
        values = f"-a '{words(opt.values)}' "
    elif opt.kind == "path":
        values = "-F "
    else:
        values = ""
    description = f" -d '{sanitize(opt.help)}'" if opt.help else ""
    return f"complete -c hydro-freq {prefix}{short}{long}{required}{values}{description}\n"


def fish_script(spec: Command) -> str:
    """Render fish completion lines driven by ``spec``."""
    lines = ["complete -c hydro-freq -f\n"]
    for path, command in walk(spec):
        ctx = context(path, command)
        if not path:
            for opt in command.options:
                lines.append(_fish_option("", opt))
            for sub in command.subcommands:
                lines.append(
                    "complete -c hydro-freq -n '__fish_use_subcommand' "
                    f"-a '{sub.name}' -d '{sanitize(sub.title)}'\n"
                )
            continue
        if len(path) == 1:
            condition = f"__fish_seen_subcommand_from {path[0]}"
        else:
            condition = (
                f"__fish_seen_subcommand_from {path[0]}; "
                f"and __fish_seen_subcommand_from {path[-1]}"
            )
        for opt in command.options:
            lines.append(_fish_option(condition, opt))
        for argument in command.arguments:
            if argument.kind == "choice":
                lines.append(
                    f"complete -c hydro-freq -n '{condition}' "
                    f"-a '{words(argument.values)}'\n"
                )
            elif argument.kind == "path":
                lines.append(f"complete -c hydro-freq -n '{condition}' -F\n")
        for sub in command.subcommands:
            lines.append(
                f"complete -c hydro-freq -n '{condition}' "
                f"-a '{sub.name}' -d '{sanitize(sub.title)}'\n"
            )
    return "".join(lines)


def render(shell: str) -> str:
    """Return the completion script for ``shell``."""
    spec = build_completion_spec()
    if shell == "bash":
        return bash_script(spec)
    if shell == "zsh":
        return zsh_script(spec)
    if shell == "fish":
        return fish_script(spec)
    raise ValueError(f"unsupported shell {shell!r}; choose from {', '.join(SHELLS)}")


def _has_completion_framework(rc: Path) -> bool:
    """Return whether a startup file already initialises compsys.

    Oh My Zsh and similar frameworks source their own ``compinit`` from a
    separate file, so check for their source line as well as an explicit call.
    """
    if not rc.exists():
        return False
    for line in rc.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "compinit" in stripped or "oh-my-zsh.sh" in stripped:
            return True
    return False


def install(shell: str, home: Path | None = None) -> list[str]:
    """Write a completion script and wire it into the shell's startup file.

    Startup files get exactly one additional line each, and only if that line
    is not already present.  Calling this twice is a no-op the second time.
    ``home`` exists so tests can use a throwaway directory instead of the real
    home directory.  The returned strings describe every change made.
    """
    if shell not in SHELLS:
        raise ValueError(f"unsupported shell {shell!r}; choose from {', '.join(SHELLS)}")
    base = Path.home() if home is None else Path(home)
    actions: list[str] = []

    if shell == "fish":
        target = base / ".config" / "fish" / "completions" / "hydro-freq.fish"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render("fish"), encoding="utf-8")
        return [f"wrote {target}"]

    target = base / ".config" / "hydro-freq" / f"completion.{shell}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(shell), encoding="utf-8")
    actions.append(f"wrote {target}")

    rc = base / (".bashrc" if shell == "bash" else ".zshrc")
    line = f'source "$HOME/.config/hydro-freq/completion.{shell}"'
    if shell == "zsh" and not _has_completion_framework(rc):
        line = "autoload -Uz compinit && compinit -u && " + line
    content = rc.read_text(encoding="utf-8") if rc.exists() else ""
    marker = f'source "$HOME/.config/hydro-freq/completion.{shell}"'
    if any(marker in existing for existing in content.splitlines()):
        actions.append(f"{rc} already configured")
    else:
        prefix = "" if not content or content.endswith("\n") else "\n"
        with rc.open("a", encoding="utf-8") as stream:
            stream.write(prefix + line + "\n")
        actions.append(f"added one line to {rc}")
    return actions
