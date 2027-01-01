"""Pure, LLM-free study-file handling for the active-research REPL.

Kept separate from the agent/REPL code so the file naming, slugification and
append behaviour can be unit-tested without a live LLM server.

Rules (grilled with the user, 2026-01):

* One study file per session, under ``notes/``. Default name is
  ``study-YYYYMMDD-HHMM.md``; ``/save <name>`` switches the target file.
* Saves always *append* a headed section — never overwrite.
* ``/save`` / ``/summarize`` append only; creating the file writes a
  ``# <title>`` header first.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_MAX_SLUG_LEN = 60


def slugify(name: str) -> str:
    """Turn a user-supplied study name into a safe filename stem.

    Directory components are dropped, so ``../../evil`` cannot escape
    ``notes/``; non-alphanumeric runs collapse to ``-``. Returns ``""``
    when nothing slugifiable remains (callers fall back to the default name).
    """
    stem = Path(name).name.strip()
    if stem.lower().endswith(".md"):
        stem = stem[:-3]
    slug = _SLUG_RE.sub("-", stem.lower()).strip("-")
    return slug[:_MAX_SLUG_LEN].strip("-")


def default_study_filename(now: datetime | None = None) -> str:
    """Timestamped default filename, e.g. ``study-20260101-1130.md``."""
    now = now or datetime.now()
    return now.strftime("study-%Y%m%d-%H%M.md")


def resolve_study_path(
    notes_dir: Path,
    name: str | None = None,
    *,
    now: datetime | None = None,
) -> Path:
    """Resolve the study file for ``name`` (or the timestamped default).

    The result is guaranteed to live directly inside ``notes_dir``.
    """
    if name:
        slug = slugify(name)
        if slug:
            return notes_dir / f"{slug}.md"
    return notes_dir / default_study_filename(now)


def format_qa_section(question: str, answer: str, *, now: datetime | None = None) -> str:
    """Markdown section for one saved question/answer exchange."""
    now = now or datetime.now()
    return (
        f"## Q&A — {now.strftime('%Y-%m-%d %H:%M')}\n\n"
        f"**Question:** {question.strip()}\n\n"
        f"**Answer:**\n\n{answer.strip()}\n"
    )


def format_summary_section(summary: str, *, now: datetime | None = None) -> str:
    """Markdown section for a ``/summarize`` synthesis."""
    now = now or datetime.now()
    return f"## Summary — {now.strftime('%Y-%m-%d %H:%M')}\n\n{summary.strip()}\n"


def append_study_section(path: Path, section: str, *, now: datetime | None = None) -> Path:
    """Append ``section`` to the study file at ``path``, creating it if needed.

    A fresh (missing or empty) file gets a ``# <stem>`` header plus a
    creation timestamp first. Existing content is never overwritten.
    """
    now = now or datetime.now()
    path.parent.mkdir(parents=True, exist_ok=True)
    section = section.strip() + "\n"
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        header = f"# {path.stem}\n\n_Created {now.strftime('%Y-%m-%d %H:%M')}._\n\n"
        path.write_text(header + section, encoding="utf-8")
    else:
        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n" + section)
    return path
