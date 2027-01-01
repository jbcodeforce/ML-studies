"""Unit tests for the LLM-free study-file store."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # code/agents

from agno_sdk.demos.active_research.store import (
    append_study_section,
    default_study_filename,
    format_qa_section,
    format_summary_section,
    resolve_study_path,
    slugify,
)

FIXED = datetime(2026, 1, 1, 11, 30)


def test_slugify_basic() -> None:
    assert slugify("My Topic!") == "my-topic"
    assert slugify("  A/B Testing  ") == "b-testing"  # only the basename is used
    assert slugify("notes.md") == "notes"


def test_slugify_cannot_escape_notes_dir() -> None:
    assert slugify("../../etc/passwd") == "passwd"
    assert slugify("..\\..\\secret") == "secret"


def test_slugify_empty_when_nothing_usable() -> None:
    assert slugify("!!!") == ""
    assert slugify("") == ""


def test_default_study_filename() -> None:
    assert default_study_filename(FIXED) == "study-20260101-1130.md"


def test_resolve_study_path_named_and_default(tmp_path: Path) -> None:
    assert resolve_study_path(tmp_path, "Quantum Bits", now=FIXED) == tmp_path / "quantum-bits.md"
    assert resolve_study_path(tmp_path, None, now=FIXED) == tmp_path / "study-20260101-1130.md"
    # Unusable name falls back to the timestamped default, still inside notes_dir.
    assert resolve_study_path(tmp_path, "!!!", now=FIXED) == tmp_path / "study-20260101-1130.md"
    assert resolve_study_path(tmp_path, "../evil", now=FIXED).parent == tmp_path


def test_format_qa_section() -> None:
    section = format_qa_section("What is X?", "X is [Source] ...", now=FIXED)
    assert section.startswith("## Q&A — 2026-01-01 11:30\n")
    assert "**Question:** What is X?" in section
    assert "**Answer:**" in section and "X is [Source]" in section


def test_append_creates_header_then_appends(tmp_path: Path) -> None:
    path = tmp_path / "study.md"
    append_study_section(path, format_qa_section("Q1", "A1", now=FIXED), now=FIXED)
    append_study_section(path, format_summary_section("Summary body.", now=FIXED), now=FIXED)

    text = path.read_text(encoding="utf-8")
    assert text.count("# study\n") == 1
    assert "## Q&A" in text and "## Summary" in text
    assert text.index("## Q&A") < text.index("## Summary")
