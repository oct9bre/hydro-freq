"""Tests for the stdlib-only terminal style and layout layer."""

from __future__ import annotations

import pytest

from hydro_freq.style import (
    Style,
    bar,
    choose_style,
    clamp_width,
    ljust,
    pack_chunks,
    pad,
    range_bar,
    rjust,
    strip,
    visible,
)

SGR = "\033["


def test_plain_style_emits_no_escape_bytes() -> None:
    style = Style.plain()
    roles = (
        style.title("t"), style.section("s"), style.strong("v"),
        style.muted("m"), style.accent("a"), style.warn("w"), style.ok("o"),
        style.rule(8),
    )
    assert all(SGR not in role for role in roles)


def test_basic_and_rich_roles_use_the_documented_codes() -> None:
    basic = Style(enabled=True, unicode=True, rich=False)
    rich = Style(enabled=True, unicode=True, rich=True)
    assert basic.title("x") == "\033[1;36mx\033[0m"
    assert rich.title("x") == "\033[1;38;5;45mx\033[0m"
    assert basic.muted("x") == "\033[2mx\033[0m"
    assert rich.muted("x") == "\033[38;5;244mx\033[0m"
    assert basic.warn("x") == "\033[33mx\033[0m"
    assert rich.warn("x") == "\033[38;5;214mx\033[0m"
    assert basic.strong("x") == rich.strong("x") == "\033[1mx\033[0m"


def test_visible_and_strip_remove_only_sgr() -> None:
    styled = "\033[1;36mHello\033[0m \033[2mworld\033[0m"
    assert visible(styled) == "Hello world"
    assert strip(styled) == visible(styled)


def test_padding_measures_visible_width() -> None:
    styled = "\033[1mabc\033[0m"
    assert ljust(styled, 6) == styled + "   "
    assert rjust(styled, 6) == "   " + styled
    assert pad(styled, 6, "right") == "   " + styled
    assert pad(styled, 6, "left") == styled + "   "


def test_choose_style_uses_the_sink_not_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    style = choose_style("auto", tty=False, encoding="UTF-8")
    assert not style.enabled
    assert style.unicode
    assert choose_style("always", tty=False, encoding="UTF-8").enabled
    assert not choose_style("never", tty=True, encoding="UTF-8").enabled


def test_no_color_overrides_always(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    style = choose_style("always", tty=True, encoding="UTF-8")
    assert not style.enabled


def test_ascii_and_basic_switch_glyphs_and_palette(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    rich = choose_style("always", tty=True, encoding="UTF-8")
    assert rich.unicode and rich.rich
    ascii_basic = choose_style(
        "always", tty=True, encoding="UTF-8", ascii_only=True, basic=True
    )
    assert not ascii_basic.unicode and not ascii_basic.rich
    assert ascii_basic.rule(3) == "\033[2m---\033[0m"


def test_clamp_width() -> None:
    assert clamp_width(None) == 80
    assert clamp_width(1000) == 120
    assert clamp_width(10) == 48
    assert clamp_width(72) == 72


def test_bar_rounds_eighths_once() -> None:
    style = Style.plain()
    assert bar(20, 100, 10, style) == "██"
    assert bar(1, 100, 10, style) == "▏"
    assert bar(0.1, 100, 10, style) == ""
    assert bar(100, 100, 10, style) == "██████████"


def test_ascii_bar_uses_hash() -> None:
    style = Style(enabled=False, unicode=False)
    assert bar(20, 100, 10, style) == "##"
    assert bar(100, 100, 10, style) == "##########"


def test_range_bar_uses_a_shared_axis() -> None:
    style = Style.plain()
    narrow = range_bar(0, 100, 40, 50, 60, style)
    wide = range_bar(0, 100, 0, 50, 100, style)
    assert narrow.startswith("├") and narrow.endswith("┤")
    assert narrow.count("━") < wide.count("━")
    assert visible(narrow).index("●") == visible(wide).index("●") == 9
    assert range_bar(1, 1, 1, 1, 1, style) == ""


def test_ascii_range_bar() -> None:
    style = Style(enabled=False, unicode=False)
    assert visible(range_bar(0, 100, 0, 50, 100, style)) == "|========*=======|"


def test_pack_chunks_never_splits_a_command() -> None:
    chunks = ["hydro-freq explain return-period", "hydro-freq explain loc"]
    lines = pack_chunks(chunks, 40)
    assert all(len(visible(line)) <= 38 for line in lines)
    assert "hydro-freq explain return-period" in " ".join(lines)
    assert "hydro-freq explain loc" in " ".join(lines)
