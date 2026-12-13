"""Tests for the lightweight ``hydro-freq explain`` entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hydro_freq.cli import completion_script, main
from hydro_freq.explanations import (
    Explanation,
    all_terms,
    format_index,
    format_term,
    lookup,
    suggest,
)

SRC = Path(__file__).resolve().parents[1] / "src"


def _run_cli(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_every_entry_is_complete_and_plain_text() -> None:
    terms = all_terms()
    assert len(terms) >= 25
    assert len({entry.term for entry in terms}) == len(terms)
    for entry in terms:
        assert isinstance(entry, Explanation)
        assert entry.title and entry.one_line and entry.text
        for marker in ("**", "##", "`", "|"):
            assert marker not in entry.text
        assert lookup(entry.term) is entry
        rendered = format_term(entry)
        assert entry.title in rendered
        assert "More:" in rendered


def test_aliases_ignore_case_spaces_and_punctuation() -> None:
    assert lookup("P-VALUE") is lookup("p-value")
    assert lookup("p value") is lookup("pvalue")
    assert lookup("Return Period") is lookup("T")
    assert lookup("L-moments") is lookup("pwm")
    assert lookup(" u ") is lookup("loc")
    assert lookup("alpha") is lookup("scale")
    assert lookup("k") is lookup("xi")
    assert lookup("confidence-level") is lookup("intervals")
    assert lookup("definitely-not-a-term") is None


def test_suggest_never_auto_corrects() -> None:
    assert suggest("p-valu") == "p-value"
    assert suggest("retrun-period") == "return-period"
    assert lookup("p-valu") is None


def test_index_lists_every_term() -> None:
    text = format_index()
    for entry in all_terms():
        assert entry.term in text


def test_explain_text(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run_cli(["explain", "p-value"], capsys)
    assert code == 0
    assert "p-value (goodness of fit)" in out
    assert "bootstrap" in out
    assert err == ""


def test_explain_no_term_and_list_show_index(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run_cli(["explain"], capsys)
    assert code == 0
    assert "Available terms" in out
    code, listed, _ = _run_cli(["explain", "--list"], capsys)
    assert code == 0
    assert listed == out


def test_explain_json_is_clean(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = _run_cli(["explain", "loc", "-j"], capsys)
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert payload["term"] == "loc"
    assert payload["aliases"][0] == "u"
    assert payload["text"]
    assert set(payload) == {
        "term", "title", "one_line", "text", "aliases", "see_also", "related",
    }

    code, out, _ = _run_cli(["explain", "--list", "-j"], capsys)
    assert code == 0
    listing = json.loads(out)
    assert [item["term"] for item in listing["terms"]] == [
        entry.term for entry in all_terms()
    ]


def test_unknown_term_is_one_friendly_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = _run_cli(["explain", "p-valu"], capsys)
    assert code == 1
    assert out == ""
    assert "unknown term 'p-valu'" in err
    assert "did you mean 'p-value'" in err
    assert len(err.splitlines()) == 2


def test_explain_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run_cli(["explain", "--help"], capsys)
    assert code == 0
    assert "usage: hydro-freq explain" in out
    assert "--list" in out


def test_global_color_flag_keeps_fast_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run_cli(["--color", "always", "explain", "ams"], capsys)
    assert code == 0
    assert "Annual Maximum Series" in out


def test_completion_offers_explain_terms() -> None:
    for shell in ("bash", "zsh", "fish"):
        script = completion_script(shell)
        assert "explain" in script
        assert "return-period" in script
        # fish spells long options with -l, the others carry the literal flag.
        assert ("-l 'list'" if shell == "fish" else "--list") in script


def test_new_style_flags_keep_the_fast_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run_cli(
        ["--ascii", "--color", "always", "explain", "ams"], capsys
    )
    assert code == 0
    assert "Annual Maximum Series" in out


def test_explain_does_not_import_the_numerical_engine() -> None:
    code = (
        "import sys; import hydro_freq.cli as cli; "
        "assert cli.main(['explain', 'p-value']) == 0; "
        "heavy = [m for m in ('numpy', 'pandas', 'scipy', 'matplotlib') "
        "if m in sys.modules]; "
        "print('HEAVY=' + ','.join(heavy))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert "HEAVY=" in result.stdout
