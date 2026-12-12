"""Tests for generated shell completion.

The spec is checked against the real argparse parsers so a new option cannot
silently disappear from completion (or linger there after it is removed).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pytest

from hydro_freq.cli import build_parser, completion_script, main
from hydro_freq.completion import (
    Command,
    Context,
    build_completion_spec,
    context,
    render,
    walk,
)

SHELLS = ("bash", "zsh", "fish")


def _parser_map() -> dict[tuple[str, ...], argparse.ArgumentParser]:
    """Return the parser for every command path, including the root."""
    root = build_parser()
    found: dict[tuple[str, ...], argparse.ArgumentParser] = {(): root}

    def visit(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> None:
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, child in action.choices.items():
                    child_path = (*path, name)
                    found[child_path] = child
                    visit(child, child_path)

    visit(root, ())
    return found


def _flags(parser: argparse.ArgumentParser) -> dict[str, set[str] | None]:
    result: dict[str, set[str] | None] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) or not action.option_strings:
            continue
        choices = getattr(action, "choices", None)
        result.update(
            (flag, set(choices) if choices is not None else None)
            for flag in action.option_strings
        )
    return result


def test_spec_paths_match_parser_paths() -> None:
    spec = build_completion_spec()
    assert {path for path, _ in walk(spec)} == set(_parser_map())


@pytest.mark.parametrize("path,command", list(walk(build_completion_spec())))
def test_spec_flags_and_choices_match_parser(path: tuple[str, ...], command: Command) -> None:
    actual = _flags(_parser_map()[path])
    ctx: Context = context(path, command)
    expected = {
        flag: set(values) if values else None
        for flags, values, _kind in ctx.value_options
        for flag in flags
    }
    for option in command.options:
        for flag in option.flags:
            if option.kind == "choice":
                expected[flag] = set(option.values)
            elif flag not in expected:
                expected[flag] = None
    assert set(ctx.options) == set(actual), path
    assert expected == actual, path


@pytest.mark.parametrize("path,command", list(walk(build_completion_spec())))
def test_spec_positionals_match_parser(path: tuple[str, ...], command: Command) -> None:
    parser = _parser_map()[path]
    actual = [
        action.dest
        for action in parser._actions
        if not action.option_strings
        and action.dest not in ("command", "project_command")
    ]
    assert [argument.name for argument in command.arguments] == actual, path


def test_families_estimators_and_terms_come_from_the_engine() -> None:
    from hydro_freq import distributions
    from hydro_freq.estimation import ESTIMATORS
    from hydro_freq.explanations import all_terms

    spec = build_completion_spec()
    analyze = next(command for path, command in walk(spec) if path == ("analyze",))
    explain = next(command for path, command in walk(spec) if path == ("explain",))
    distribution = next(o for o in analyze.options if "--distribution" in o.flags)
    estimator = next(o for o in analyze.options if "--estimator" in o.flags)
    assert set(distribution.values) == set(distributions.available_families())
    assert set(estimator.values) == set(ESTIMATORS)
    assert explain.arguments[0].values == tuple(e.term for e in all_terms())


def test_scripts_are_deterministic_and_cover_every_command() -> None:
    for shell in SHELLS:
        script = render(shell)
        assert script == render(shell)
        assert script == completion_script(shell)
        for name in ("analyze", "compare", "hyfran", "project", "plot", "select", "explain"):
            assert name in script, (shell, name)


def test_scripts_complete_option_values() -> None:
    bash = render("bash")
    zsh = render("zsh")
    fish = render("fish")
    for script in (bash, zsh, fish):
        assert "pearson3" in script
        assert "gringorten" in script
        assert "return-period" in script
    assert "-d|--distribution) vals=(gamma gev" in bash
    assert '"project:run")' in bash
    assert "project run" not in bash  # the dispatcher uses cmd:sub, not prose
    assert "compdef _hydro_freq hydro-freq" in zsh
    assert 'if (( $+words && $+CURRENT )); then _hydro_freq "$@"; fi' in zsh
    assert "complete -c hydro-freq -f" in fish
    assert "__fish_seen_subcommand_from run" in fish


def test_options_do_not_leak_across_commands() -> None:
    def arm(script: str, label: str) -> str:
        start = script.index(f'    "{label}")\n')
        end = script.index("      ;;\n", start)
        return script[start:end]

    bash = render("bash")
    assert "--plot-kind" in arm(bash, "analyze:")
    assert "--plot-kind" in arm(bash, "plot:")
    assert "--plot-kind" not in arm(bash, "compare:")
    assert "--diagnostics" not in arm(bash, "plot:")
    assert "--list" in arm(bash, "explain:")
    assert "--list" not in arm(bash, "analyze:")


def test_bash_script_dispatches_to_option_values(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    script = tmp_path / "completion.bash"
    script.write_text(render("bash"), encoding="utf-8")
    code = (
        f"source {str(script)!r}\n"
        'COMP_WORDS=(hydro-freq analyze -d "")\n'
        "COMP_CWORD=3\n_hydro_freq\n"
        'printf "%s\\n" "${COMPREPLY[@]}"\n'
    )
    result = subprocess.run([bash, "-c", code], capture_output=True, text=True, check=True)
    assert "pearson3" in result.stdout
    assert "gumbel" in result.stdout


def test_zsh_script_dispatches_to_command_values(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("zsh is not installed")
    script = tmp_path / "_hydro-freq"
    script.write_text(render("zsh"), encoding="utf-8")
    code = (
        "compdef() { :; }\n"
        '_values() { print -r -- $*; }\n'
        '_describe() { print -r -- $*; }\n'
        '_files() { print -r -- files; }\n'
        f"source {str(script)!r}\n"
        'words=(hydro-freq explain "")\nCURRENT=3\n_hydro_freq\n'
    )
    result = subprocess.run([zsh, "-c", code], capture_output=True, text=True, check=True)
    assert "return-period" in result.stdout


def test_zsh_script_runs_when_autoloaded(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("zsh is not installed")
    script = tmp_path / "_hydro-freq"
    script.write_text(render("zsh"), encoding="utf-8")
    code = (
        f"fpath=({str(tmp_path)!r} $fpath)\n"
        "autoload -Uz _hydro-freq\n"
        "compdef() { :; }\n"
        '_values() { print -r -- $*; }\n'
        '_describe() { print -r -- $*; }\n'
        '_files() { print -r -- files; }\n'
        'words=(hydro-freq ""); CURRENT=2\n_hydro-freq\n'
    )
    result = subprocess.run([zsh, "-c", code], capture_output=True, text=True, check=True)
    assert "command" in result.stdout


def test_zsh_script_is_inert_when_sourced(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("zsh is not installed")
    script = tmp_path / "completion.zsh"
    script.write_text(render("zsh"), encoding="utf-8")
    code = (
        "compdef() { :; }\n"
        '_values() { print -r -- "values called"; }\n'
        '_describe() { print -r -- "describe called"; }\n'
        f"source {str(script)!r}\n"
    )
    result = subprocess.run([zsh, "-c", code], capture_output=True, text=True, check=True)
    assert "called" not in result.stdout


@pytest.mark.parametrize("shell", ("bash", "zsh"))
def test_install_adds_one_clean_line(tmp_path: Path, shell: str) -> None:
    from hydro_freq.completion import install

    rc = tmp_path / (".bashrc" if shell == "bash" else ".zshrc")
    rc.write_text("export PATH=foo\n", encoding="utf-8")
    actions = install(shell, home=tmp_path)
    target = tmp_path / ".config" / "hydro-freq" / f"completion.{shell}"
    assert target.read_text(encoding="utf-8") == render(shell)
    lines = rc.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "export PATH=foo"
    assert len(lines) == 2, lines
    assert lines[1].endswith(f'source "$HOME/.config/hydro-freq/completion.{shell}"')
    if shell == "zsh":
        assert lines[1].startswith("autoload -Uz compinit")
    before = rc.read_text(encoding="utf-8")
    assert install(shell, home=tmp_path)[-1].endswith("already configured")
    assert rc.read_text(encoding="utf-8") == before
    assert any("wrote" in action for action in actions)


def test_install_zsh_does_not_duplicate_oh_my_zsh_compinit(tmp_path: Path) -> None:
    from hydro_freq.completion import install

    rc = tmp_path / ".zshrc"
    rc.write_text("source $ZSH/oh-my-zsh.sh\n", encoding="utf-8")
    install("zsh", home=tmp_path)
    lines = rc.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1] == 'source "$HOME/.config/hydro-freq/completion.zsh"'


def test_install_fish_needs_no_startup_edit(tmp_path: Path) -> None:
    from hydro_freq.completion import install

    install("fish", home=tmp_path)
    target = tmp_path / ".config" / "fish" / "completions" / "hydro-freq.fish"
    assert target.read_text(encoding="utf-8") == render("fish")
    assert not (tmp_path / ".zshrc").exists()
    assert not (tmp_path / ".bashrc").exists()


def test_install_rejects_unknown_shell(tmp_path: Path) -> None:
    from hydro_freq.completion import install

    with pytest.raises(ValueError, match="unsupported shell"):
        install("powershell", home=tmp_path)


def test_cli_install_flag_uses_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert main(["--install-completion", "fish"]) == 0
    target = tmp_path / ".config" / "fish" / "completions" / "hydro-freq.fish"
    assert target.exists()


def test_unknown_shell_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported shell"):
        render("powershell")


def test_choice_options_require_values() -> None:
    from hydro_freq.completion import choice

    with pytest.raises(ValueError, match="no values"):
        choice("-d/--distribution", "Family", ())
