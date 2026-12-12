"""Tests for the canonical decisions table and its generated outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hydro_freq.cli import main
from hydro_freq.decisions import (
    CONVENTION,
    DECISIONS,
    STATUSES,
    all_decisions,
    format_cheatsheet_section,
    format_markdown,
    format_text,
    hyfran_decisions,
    sync,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_every_decision_is_complete() -> None:
    assert len(DECISIONS) >= 15
    for entry in all_decisions():
        assert entry.topic and entry.ours and entry.alternative and entry.evidence
        assert entry.status in STATUSES
        assert entry.detail
        evidence_path = ROOT / entry.evidence.split(" ")[0]
        assert evidence_path.exists(), evidence_path
        assert set(entry.to_dict()) == {
            "topic", "status", "ours", "alternative", "evidence", "detail",
        }


def test_key_numbers_come_from_verified_sources() -> None:
    blob = "\n".join(
        f"{e.topic} {e.ours} {e.alternative} {e.detail}" for e in all_decisions()
    )
    for value in (
        "43.8002", "14.5090", "0.255857", "87.9", "141.0", "171.0",
        "45.3914", "19.0869", "133.19", "45.9299", "16.5729", "122.17",
        "3.3188", "3.32", "df=6", "0.7679",
    ):
        assert value in blob


def test_status_groups() -> None:
    groups = {entry.status for entry in all_decisions()}
    assert groups == set(STATUSES)
    subset = hyfran_decisions()
    assert subset
    assert all(entry.status != CONVENTION for entry in subset)
    assert any(entry.topic == "GEV MLE parameters" for entry in subset)
    assert not any(entry.topic == "AMS sample" for entry in subset)


def test_text_and_markdown_render_every_topic() -> None:
    text = format_text()
    markdown = format_markdown()
    for entry in all_decisions():
        assert entry.topic in text
        assert entry.topic in markdown
    assert "Reading the statuses" in markdown
    assert "Generated from `src/hydro_freq/decisions.py`" in markdown
    assert "DECISIONS — verified conventions and differences" in text


def test_cheatsheet_section_has_markers_and_key_rows() -> None:
    section = format_cheatsheet_section()
    assert section.startswith("<!-- BEGIN GENERATED DECISIONS -->")
    assert section.endswith("<!-- END GENERATED DECISIONS -->")
    assert "| GEV MLE parameters | Matched |" in section
    assert "Full table with evidence" in section


def test_sync_is_idempotent(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    cheat = tmp_path / "docs" / "cheat-sheet.md"
    cheat.write_text(
        "intro\n<!-- BEGIN GENERATED DECISIONS -->\nstale\n"
        "<!-- END GENERATED DECISIONS -->\noutro\n",
        encoding="utf-8",
    )
    written = sync(tmp_path)
    assert written == [str(tmp_path / "docs" / "decisions.md"), str(cheat)]
    first = cheat.read_text(encoding="utf-8")
    assert "stale" not in first
    assert "intro" in first and "outro" in first
    sync(tmp_path)
    assert cheat.read_text(encoding="utf-8") == first
    assert (tmp_path / "docs" / "decisions.md").read_text(encoding="utf-8") == format_markdown()


def test_sync_requires_markers(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "cheat-sheet.md").write_text("no markers here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="markers"):
        sync(tmp_path)


def test_explain_decisions(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(["explain", "decisions"], capsys)
    assert code == 0
    assert err == ""
    assert "GEV MLE parameters [Matched]" in out
    assert "Gumbel MLE [Deliberate difference]" in out
    assert "Bootstrap quantile intervals [Not verified]" in out

    code, out, err = _run(["explain", "decisions", "-j"], capsys)
    assert code == 0 and err == ""
    payload = json.loads(out)
    assert payload["term"] == "decisions"
    assert [item["topic"] for item in payload["decisions"]] == [
        entry.topic for entry in all_decisions()
    ]


def test_explain_hyfran_shows_only_hyfran_decisions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run(["explain", "hyfran"], capsys)
    assert code == 0
    assert "GEV MLE parameters [Matched]" in out
    assert "Gumbel MLE [Deliberate difference]" in out
    assert "AMS sample [Convention]" not in out


def test_decisions_stay_lightweight() -> None:
    code = (
        "import sys; import hydro_freq.cli as cli; "
        "assert cli.main(['explain', 'decisions']) == 0; "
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


def test_module_cli_prints_markdown() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-m", "hydro_freq.decisions", "--markdown"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert result.stdout.strip() == format_markdown().strip()
