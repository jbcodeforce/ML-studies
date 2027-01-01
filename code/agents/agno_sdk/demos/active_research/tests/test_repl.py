"""Unit tests for the REPL session logic, driven by a fake LLM runner.

No live oMLX server needed: the runner returns canned answers and records
the prompts it was given, so prompt construction and file side-effects are
asserted directly.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # code/agents

from agno.run.agent import RunEvent

from agno_sdk.demos.active_research.repl import (
    ActiveResearchSession,
    build_question_prompt,
    build_search_prompt,
    run_streaming,
)

FIXED = datetime(2026, 1, 1, 11, 30)


class FakeRunner:
    def __init__(self, answers: list[str] | None = None) -> None:
        self.prompts: list[str] = []
        self._answers = list(answers or ["Answer [Source] with [Web] https://example.test"])

    def __call__(self, prompt: str, session_id: str) -> str:
        self.prompts.append(prompt)
        return self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]


def make_session(tmp_path: Path, runner: FakeRunner | None = None) -> ActiveResearchSession:
    return ActiveResearchSession(
        runner or FakeRunner(),
        notes_dir=tmp_path / "notes",
        session_id="test-session",
        print_fn=lambda *args, **kwargs: None,
        now=lambda: FIXED,
    )


def test_question_prompt_includes_source_and_source_first_rule() -> None:
    prompt = build_question_prompt("Why?", "The source says X.")
    assert "The source says X." in prompt
    assert "Answer from the source first" in prompt


def test_search_prompt_reconciles_only_with_source() -> None:
    assert "Agree / Contradict / Extends" in build_search_prompt("q", "source text")
    assert "no source loaded" in build_search_prompt("q", None)


def test_paste_replaces_source_and_load_reads_file(tmp_path: Path) -> None:
    session = make_session(tmp_path)
    assert session.paste(["first line", "", "/end", "ignored"])
    assert session.source == "first line"
    assert session.paste(["second"])  # EOF ends the paste
    assert session.source == "second"
    assert not session.paste(["   ", "/end"])  # empty paste keeps the old source
    assert session.source == "second"

    doc = tmp_path / "doc.md"
    doc.write_text("from file", encoding="utf-8")
    assert session.load(str(doc))
    assert session.source == "from file"
    assert not session.load(str(tmp_path / "missing.md"))
    assert session.source == "from file"


def test_save_guards_empty_and_appends_last_exchange(tmp_path: Path) -> None:
    runner = FakeRunner()
    session = make_session(tmp_path, runner)
    assert not session.save()  # nothing asked yet, no file created
    assert not session.target_path.exists()

    session.handle_line("What is X?", input_fn=lambda prompt: "")
    assert session.handle_line("/save", input_fn=lambda prompt: "")
    text = session.target_path.read_text(encoding="utf-8")
    assert session.target_path.name == "study-20260101-1130.md"
    assert "## Q&A" in text and "What is X?" in text and "Answer [Source]" in text

    session.handle_line("/save my-topic", input_fn=lambda prompt: "")
    assert session.target_path == tmp_path / "notes" / "my-topic.md"
    assert "## Q&A" in session.target_path.read_text(encoding="utf-8")


def test_search_tracks_last_exchange_and_clear_drops_source_only(tmp_path: Path) -> None:
    runner = FakeRunner()
    session = make_session(tmp_path, runner)
    session.source = "source"
    session.handle_line("/search latest news", input_fn=lambda prompt: "")
    assert session.last_exchange is not None
    assert session.last_exchange[0] == "/search latest news"
    assert "latest news" in runner.prompts[0]

    session.handle_line("/clear", input_fn=lambda prompt: "")
    assert session.source is None
    assert session.last_exchange is not None  # history/file state preserved


def test_summarize_guards_empty_and_appends(tmp_path: Path) -> None:
    runner = FakeRunner(["# Key ideas\n- X"])
    session = make_session(tmp_path, runner)
    assert not session.summarize()  # no source, no exchanges
    assert not session.target_path.exists()

    session.source = "source text"
    assert session.summarize()  # source-only synthesis is allowed
    text = session.target_path.read_text(encoding="utf-8")
    assert "## Summary" in text and "Key ideas" in text
    # /summarize does not become the savable last exchange.
    assert session.last_exchange is None


def test_unknown_command_and_exit(tmp_path: Path) -> None:
    session = make_session(tmp_path)
    assert session.handle_line("/frobnicate", input_fn=lambda prompt: "")
    assert not session.handle_line("/exit", input_fn=lambda prompt: "")
    assert not session.handle_line("bye", input_fn=lambda prompt: "")
    assert session.handle_line("", input_fn=lambda prompt: "")  # empty: keep going


class FakeAgent:
    """Yields run_content events, like a streamed agno run."""

    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas

    def run(self, prompt: str, session_id: str, **kwargs: object) -> list[object]:
        return [
            SimpleNamespace(event=RunEvent.tool_call_started, tool=SimpleNamespace(tool_name="web_search", tool_args={})),
            *(SimpleNamespace(event=RunEvent.run_content, content=d) for d in self._deltas),
        ]


def test_run_streaming_accumulates_deltas() -> None:
    printed: list[str] = []
    result = run_streaming(FakeAgent(["Hello ", "world"]), "prompt", "sid", print_fn=lambda *a, **k: printed.append("".join(str(x) for x in a)))
    assert result == "Hello world"
    assert any("[tool: web_search" in chunk for chunk in printed)
