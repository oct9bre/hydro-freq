"""Tests for the generated facts blocks in the prose documentation."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hydro_freq.canonical import (
    BEGIN,
    END,
    FACTS,
    RENDERERS,
    check,
    sync,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def test_facts_are_complete_and_json_safe() -> None:
    payload = FACTS.to_dict()
    assert payload["test_count"] >= 500
    assert payload["gev_loc"] == 43.8002
    assert payload["gev_scale"] == 14.5090
    assert payload["chi2"] == 3.3188
    assert payload["fingerprint"].startswith("fea85dc")
    assert "-n 300" in payload["fingerprint_settings"]
    assert json.loads(json.dumps(payload)) == payload


def test_every_doc_has_exactly_one_marker_pair() -> None:
    for name in RENDERERS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert text.count(BEGIN) == 1, name
        assert text.count(END) == 1, name
        assert text.index(BEGIN) < text.index(END), name


def test_check_reports_clean_docs() -> None:
    assert check(ROOT) == []


def test_sync_is_idempotent_and_preserves_surrounding_text(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    for name in RENDERERS:
        shutil.copy(ROOT / name, tmp_path / name)
    before = {name: (tmp_path / name).read_text(encoding="utf-8") for name in RENDERERS}

    written = sync(tmp_path)
    assert written == [str(tmp_path / name) for name in RENDERERS]

    after = {name: (tmp_path / name).read_text(encoding="utf-8") for name in RENDERERS}
    for name in RENDERERS:
        outside_before = before[name].split(BEGIN)[0]
        outside_after = after[name].split(BEGIN)[0]
        assert outside_before == outside_after, name
    assert check(tmp_path) == []

    sync(tmp_path)
    assert {name: (tmp_path / name).read_text(encoding="utf-8") for name in RENDERERS} == after


def test_sync_repairs_stale_block(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    for name in RENDERERS:
        shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / "docs" / "cheat-sheet.md").write_text(
        f"intro\n{BEGIN}\nold value 999\n{END}\noutro\n", encoding="utf-8"
    )
    sync(tmp_path)
    text = (tmp_path / "docs" / "cheat-sheet.md").read_text(encoding="utf-8")
    assert "old value 999" not in text
    assert "43.8002" in text
    assert text.startswith("intro\n") and text.endswith("outro\n")


def test_rendered_blocks_contain_canonical_values() -> None:
    cheat = (ROOT / "docs" / "cheat-sheet.md").read_text(encoding="utf-8")
    block = cheat.split(BEGIN, 1)[1].split(END, 1)[0]
    for value in ("43.8002", "14.5090", "133.19", "122.17", "3.3188"):
        assert value in block
    assert "historical run, not a live value" in block


def test_module_cli() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    facts = subprocess.run(
        [sys.executable, "-m", "hydro_freq.canonical", "--facts"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert json.loads(facts.stdout) == FACTS.to_dict()

    checked = subprocess.run(
        [sys.executable, "-m", "hydro_freq.canonical", "--check"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert "up to date" in checked.stdout


def test_test_count_matches_pytest_collection() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only"],
        capture_output=True, text=True, env=env, cwd=ROOT, check=True,
    )
    match = re.search(r"(\d+) tests? collected", result.stdout)
    assert match is not None, result.stdout[-500:]
    assert int(match.group(1)) == FACTS.test_count
