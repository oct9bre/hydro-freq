"""Terminal styling and layout primitives for Hydro-Freq's text reports.

This module is deliberately standard-library only. It must stay importable
from the CLI's fast ``explain`` path, which never loads the numerical engine.
Colour is decided by the caller from the *sink*; nothing here calls
``isatty()`` or inspects a file destination.
"""

from __future__ import annotations

import math
import os
import re
import textwrap
from dataclasses import dataclass
from typing import Iterable, Sequence

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Eight partial blocks, from a sliver to almost full.
_PARTIAL = "▏▎▍▌▋▊▉"


@dataclass(frozen=True)
class Style:
    """A palette with three switches. Call sites use roles, not raw codes."""

    enabled: bool = True
    unicode: bool = True
    rich: bool = True

    @classmethod
    def plain(cls) -> "Style":
        """A fully plain style: no SGR, but UTF-8 glyphs still render."""
        return cls(enabled=False, unicode=True, rich=False)

    def _pick(self, rich: str, basic: str) -> str:
        return rich if self.rich else basic

    def title(self, text: str) -> str:
        return _paint(self._pick("1;38;5;45", "1;36"), text) if self.enabled else text

    def section(self, text: str) -> str:
        return _paint(self._pick("1;38;5;45", "1;36"), text) if self.enabled else text

    def strong(self, text: str) -> str:
        return _paint("1", text) if self.enabled else text

    def muted(self, text: str) -> str:
        return _paint(self._pick("38;5;244", "2"), text) if self.enabled else text

    def accent(self, text: str) -> str:
        return _paint(self._pick("38;5;45", "36"), text) if self.enabled else text

    def warn(self, text: str) -> str:
        return _paint(self._pick("38;5;214", "33"), text) if self.enabled else text

    def ok(self, text: str) -> str:
        """Reserved. Never use colour to declare a statistical verdict."""
        return _paint(self._pick("38;5;79", "32"), text) if self.enabled else text

    def rule(self, width: int) -> str:
        if width <= 0:
            return ""
        return self.muted("─" * width if self.unicode else "-" * width)

    def bullet(self) -> str:
        return "·" if self.unicode else "-"

    def dash(self) -> str:
        return "—" if self.unicode else "--"


def _paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def paint(code: str, text: str) -> str:
    """Return ``text`` wrapped in one SGR code."""
    return _paint(code, text)


def visible(text: str) -> str:
    """Return ``text`` with SGR removed; use this for every width measurement."""
    return ANSI_RE.sub("", text)


#: Alias used by callers that strip a whole rendered block.
strip = visible


def ljust(text: str, width: int) -> str:
    return text + " " * max(0, width - len(visible(text)))


def rjust(text: str, width: int) -> str:
    return " " * max(0, width - len(visible(text))) + text


def pad(text: str, width: int, align: str) -> str:
    """Pad by visible width, preserving any SGR inside ``text``."""
    return rjust(text, width) if align == "right" else ljust(text, width)


def choose_style(
    color: str,
    *,
    tty: bool,
    encoding: str,
    ascii_only: bool = False,
    basic: bool = False,
) -> Style:
    """Build one Style from the already-known sink properties."""
    if os.environ.get("NO_COLOR"):
        enabled = False
    elif color == "always":
        enabled = True
    elif color == "never":
        enabled = False
    else:
        enabled = tty
    unicode_glyphs = not ascii_only and "utf" in encoding.lower()
    term = os.environ.get("TERM", "")
    colorterm = os.environ.get("COLORTERM", "")
    rich = not basic and (
        "256color" in term or colorterm in ("truecolor", "24bit")
    )
    return Style(enabled=enabled, unicode=unicode_glyphs, rich=rich)


def clamp_width(
    value: int | None, *, default: int = 80, lo: int = 48, hi: int = 120
) -> int:
    """Clamp a column count, falling back to ``default`` when unset."""
    if value is None:
        value = default
    return max(lo, min(hi, int(value)))


class Report:
    """A small layout engine: header, sections, key/value rows and tables."""

    def __init__(self, style: Style, width: int) -> None:
        self.s = style
        self.width = max(48, width)
        self.lines: list[str] = []

    def blank(self) -> None:
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def header(self, title: str, right: str, subtitle: str) -> None:
        """Masthead with a right-aligned dataset name; no truncation."""
        available = self.width - 2
        if len(visible(title)) + 3 + len(visible(right)) <= available:
            self.lines.append(
                "  " + ljust(title, available - len(visible(right))) + right
            )
        else:
            self.lines.append("  " + title)
            self.lines.append("  " + right)
        self.lines.append("  " + subtitle)

    def section(self, title: str, *, upper: bool = True) -> None:
        self.blank()
        label = title.upper() if upper else title
        head = f"  {self.s.section(label)} "
        self.lines.append(head + self.s.rule(self.width - len(visible(head)) - 2))

    def kv(self, label: str, value: str, *, label_width: int = 16) -> None:
        self.lines.append(
            f"  {self.s.muted(ljust(label, label_width))} {value}"
        )

    def table(
        self,
        headers: Sequence[str],
        rows: Iterable[Sequence[tuple[str, str]]],
        aligns: Sequence[str],
        *,
        gap: int = 3,
    ) -> None:
        """Rows are ``(plain, styled)`` cell pairs; plain text sets widths."""
        materialised = list(rows)
        plain_rows = [[plain for plain, _ in row] for row in materialised]
        widths = [
            max([len(visible(h))] + [len(visible(row[i])) for row in plain_rows])
            for i, h in enumerate(headers)
        ]
        header = (" " * gap).join(
            pad(self.s.muted(h), widths[i], aligns[i]) if h else " " * widths[i]
            for i, h in enumerate(headers)
        )
        self.lines.append("  " + header.rstrip())
        self.lines.append("  " + (" " * gap).join(self.s.rule(w) for w in widths))
        for row in materialised:
            cells = [
                pad(styled, widths[i], aligns[i]) for i, (_, styled) in enumerate(row)
            ]
            self.lines.append("  " + (" " * gap).join(cells).rstrip())

    def note(self, text: str) -> None:
        wrapped = textwrap.wrap(
            text, width=max(24, self.width - 10), break_long_words=False
        ) or [""]
        self.lines.append(f"  {self.s.warn('!')} {wrapped[0]}")
        for extra in wrapped[1:]:
            self.lines.append("    " + extra)

    def render(self) -> str:
        return "\n".join(self.lines)


def bar(value: float, maximum: float, width: int, style: Style) -> str:
    """A proportional bar; length is the value, not a decoration."""
    if width <= 0 or maximum <= 0:
        return ""
    try:
        fraction = value / maximum
    except (TypeError, ZeroDivisionError):
        fraction = 0.0
    if not math.isfinite(fraction):
        fraction = 0.0
    eighths = int(round(max(0.0, min(1.0, fraction)) * width * 8))
    whole, rest = divmod(eighths, 8)
    if style.unicode:
        partial = _PARTIAL[rest - 1] if rest else ""
        return style.muted("█" * whole + partial)
    return style.muted("#" * max(0, round(eighths / 8)))


def range_bar(
    axis_lo: float,
    axis_hi: float,
    lower: float,
    estimate: float,
    upper: float,
    style: Style,
    width: int = 16,
) -> str:
    """Draw one interval on a shared axis, so widening is visible."""
    values = (axis_lo, axis_hi, lower, estimate, upper)
    if width <= 0 or not all(math.isfinite(float(v)) for v in values):
        return ""
    if axis_hi <= axis_lo:
        return ""
    span = axis_hi - axis_lo

    def place(value: float) -> int:
        return max(0, min(width - 1, int(round((value - axis_lo) / span * (width - 1)))))

    lo_pos, hi_pos, marker = place(lower), place(upper), place(estimate)
    if style.unicode:
        body = ["─"] * width
        for i in range(lo_pos, hi_pos + 1):
            body[i] = "━"
        body[marker] = "●"
        return style.muted("├" + "".join(body) + "┤")
    body = ["-"] * width
    for i in range(lo_pos, hi_pos + 1):
        body[i] = "="
    body[marker] = "*"
    return style.muted("|" + "".join(body) + "|")


def pack_chunks(chunks: Sequence[str], width: int) -> list[str]:
    """Pack complete chunks into lines; never split a command."""
    lines: list[str] = []
    line = ""
    for chunk in chunks:
        trial = chunk if not line else line + "   " + chunk
        if line and len(visible(trial)) > width - 2:
            lines.append(line)
            line = chunk
        else:
            line = trial
    if line:
        lines.append(line)
    return lines
