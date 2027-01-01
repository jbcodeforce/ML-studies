"""Active research: a REPL to study a pasted text with a researching agent.

Start the oMLX server first (see ``code/agents/README.md``), then::

    cd python && uv sync --extra agents
    cd ../code/agents
    uv run python -m agno_sdk.demos.active_research

The agent answers from the pasted source first and uses DuckDuckGo web
search (no API key) only to complement gaps. The session accumulates into
a markdown study file under ``notes/``.

Commands::

    /paste              read a multi-line source text until a line ``/end``
    /load <path>        read a source text from a file
    /search <query>     web-first research, then reconcile with the source
    /summarize          synthesize the session into the study file
    /save [name]        append the last Q&A to the study file (switches
                        target file when <name> is given)
    /clear              drop the source text (history and file are kept)
    /help               list commands
    /exit               quit (also: ``bye`` or Ctrl-D)

Any other line is a question about the current source.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, TextIO

try:
    # Run as a module (from code/ or agents/):
    #   uv run python -m agno_sdk.demos.active_research
    from ...config import (
        DEFAULT_LLM_API_KEY,
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        DEFAULT_LLM_TEMPERATURE,
    )
except ImportError:
    # Run as a bare script: __package__ is None, so fall back to an absolute
    # import via the agents/ directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from agno_sdk.config import (
        DEFAULT_LLM_API_KEY,
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        DEFAULT_LLM_TEMPERATURE,
    )

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai.like import OpenAILike
from agno.run.agent import RunEvent
from agno.tools.duckduckgo import DuckDuckGoTools

from .store import (
    append_study_section,
    default_study_filename,
    format_qa_section,
    format_summary_section,
    resolve_study_path,
)

MAX_TOOL_CALLS = 5
HELP_TEXT = """\
-------------------------------------------------------------------------
Commands:
  /paste              paste a source text (ends with a line '/end')
  /load <path>        load a source text from a file
  /search <query>     web-first research, reconciled with the source
  /summarize          synthesize the session into the study file
  /save [name]        append the last Q&A to the study file
  /clear              drop the source text (keeps history and study file)
  /help               show this help
  /exit               quit

Any other line is a question about the current source. Plain questions are
answered [Source]-first; web findings are labelled [Web] with URLs."""

INSTRUCTIONS = """\
You are an active-research tutor helping a user study a text they pasted.
The user is building a markdown study of what they learn.

## Grounding (strict)
- Answer from the pasted source first. Tag claims from the source [Source]
  and web findings [Web] with their source URL.
- If something is not in the source, say so explicitly — never imply the
  source says something it does not.
- Use web search only to complement gaps in the source, unless the user
  asks for a web-first /search, in which case research first and then
  reconcile with the source under the headings: Agree, Contradict, Extends
  (omit a heading if it does not apply; if there is no source, say so and
  answer from the web only).

## Summaries
When asked to summarize the session, synthesize the source, the questions
and the web findings learned so far into exactly these sections:
Key ideas, Evidence ([Source]/[Web] with URLs), Open questions, Sources.

Be concise and concrete. Prefer the user's level of detail; do not pad.
"""

Runner = Callable[[str, str], str]  # (prompt, session_id) -> accumulated answer


def build_agent() -> Agent:
    """Single researching agent backed by the local oMLX server."""
    model = OpenAILike(
        id=DEFAULT_LLM_MODEL,
        base_url=DEFAULT_LLM_BASE_URL,
        temperature=DEFAULT_LLM_TEMPERATURE,
        api_key=DEFAULT_LLM_API_KEY,
    )
    return Agent(
        name="Active Research",
        model=model,
        instructions=INSTRUCTIONS,
        tools=[DuckDuckGoTools(backend="auto", fixed_max_results=3)],
        db=SqliteDb(db_file="tmp/active_research.db"),
        # Hard cap: the 6th tool call is rejected instead of looping.
        tool_call_limit=MAX_TOOL_CALLS,
        add_datetime_to_context=True,
        add_history_to_context=True,
        num_history_runs=5,
        markdown=True,
    )


def run_streaming(
    agent: Agent,
    prompt: str,
    session_id: str,
    *,
    print_fn: Callable[..., None] = print,
) -> str:
    """Stream one run to the console and return the accumulated answer text."""
    parts: list[str] = []
    for event in agent.run(prompt, session_id=session_id, stream=True, stream_events=True):
        if event.event == RunEvent.tool_call_started:
            print_fn(f"\n[tool: {event.tool.tool_name}({event.tool.tool_args})]", flush=True)
        elif event.event == RunEvent.run_content and event.content:
            print_fn(event.content, end="", flush=True)
            parts.append(event.content)
        elif event.event == RunEvent.run_error:
            print_fn(f"\n[error: {event.content}]", flush=True)
    return "".join(parts).strip()


def _source_block(source: str | None) -> str:
    if not source:
        return "No source text is loaded. Ask the user to /paste or /load one, or answer from the web only and say so."
    return f"--- SOURCE TEXT ---\n{source.strip()}\n--- END SOURCE ---"


def build_question_prompt(question: str, source: str | None) -> str:
    return (
        f"{_source_block(source)}\n\n"
        f"Question: {question}\n\n"
        "Answer from the source first ([Source]). Use web search only to "
        "complement what the source does not cover, labelling web findings "
        "[Web] with URLs."
    )


def build_search_prompt(query: str, source: str | None) -> str:
    reconcile = (
        "Then reconcile with the source: Agree / Contradict / Extends."
        if source
        else "There is no source loaded: answer from the web only and say so."
    )
    return (
        f"{_source_block(source)}\n\n"
        f"Research query: {query}\n\n"
        f"Research the web first ([Web], with URLs). {reconcile}"
    )


def build_summarize_prompt(source: str | None) -> str:
    return (
        f"{_source_block(source)}\n\n"
        "Summarize everything learned in this session — the source, the "
        "questions asked and the web findings — into the study sections "
        "specified in your instructions (Key ideas, Evidence, Open "
        "questions, Sources). Use [Source]/[Web] labels with URLs."
    )


class ActiveResearchSession:
    """REPL state: current source, last exchange, target study file.

    ``runner`` is injected so tests can drive the REPL without a live LLM;
    in production it streams via :func:`run_streaming`.
    """

    def __init__(
        self,
        runner: Runner,
        *,
        notes_dir: Path,
        session_id: str | None = None,
        print_fn: Callable[..., None] = print,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._runner = runner
        self.notes_dir = notes_dir
        self.session_id = session_id or str(uuid.uuid4())
        self._print = print_fn
        self._now = now
        self.source: str | None = None
        self.last_exchange: tuple[str, str] | None = None
        self.target_path = notes_dir / default_study_filename(now())

    # -- agent-backed commands -------------------------------------------------
    def ask(self, question: str) -> str:
        answer = self._runner(build_question_prompt(question, self.source), self.session_id)
        if answer:
            self.last_exchange = (question, answer)
        return answer

    def search(self, query: str) -> str:
        answer = self._runner(build_search_prompt(query, self.source), self.session_id)
        if answer:
            self.last_exchange = (f"/search {query}", answer)
        return answer

    def summarize(self) -> bool:
        if self.source is None and self.last_exchange is None:
            self._print("Nothing to summarize yet: /paste or /load a text first, or ask a question.")
            return False
        summary = self._runner(build_summarize_prompt(self.source), self.session_id)
        if not summary:
            self._print("No summary produced; nothing written.")
            return False
        path = append_study_section(
            self.target_path,
            format_summary_section(summary, now=self._now()),
            now=self._now(),
        )
        self._print(f"\nSummary appended to {path}")
        return True

    # -- local commands --------------------------------------------------------
    def paste(self, lines: Iterable[str]) -> bool:
        """Consume lines until a ``/end`` line (or EOF); replace the source."""
        collected: list[str] = []
        for line in lines:
            if line.strip() == "/end":
                break
            collected.append(line)
        text = "\n".join(collected).strip()
        if not text:
            self._print("Empty paste — source unchanged. End a paste with a line '/end'.")
            return False
        self.source = text
        self._print(f"Source loaded ({len(text)} characters). Ask a question, or /search to research the web.")
        return True

    def load(self, path: str) -> bool:
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            self._print(f"Could not load {path!r}: {exc}")
            return False
        if not text:
            self._print(f"{path!r} is empty — source unchanged.")
            return False
        self.source = text
        self._print(f"Source loaded from {path} ({len(text)} characters).")
        return True

    def clear(self) -> None:
        self.source = None
        self._print("Source cleared. Chat history and the study file are kept.")

    def save(self, name: str | None = None) -> bool:
        if self.last_exchange is None:
            self._print("Nothing to save yet: ask a question or run a /search first.")
            return False
        if name:
            self.target_path = resolve_study_path(self.notes_dir, name, now=self._now())
        question, answer = self.last_exchange
        path = append_study_section(
            self.target_path,
            format_qa_section(question, answer, now=self._now()),
            now=self._now(),
        )
        self._print(f"Saved to {path}")
        return True

    # -- dispatch --------------------------------------------------------------
    def handle_line(self, line: str, input_fn: Callable[[str], str] = input) -> bool:
        """Handle one input line. Returns False when the REPL should exit."""
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.lower() == "bye":
            return False
        if not stripped.startswith("/"):
            self.ask(stripped)  # streamed by the runner; do not re-print
            return True

        command, _, arg = stripped.partition(" ")
        arg = arg.strip()
        if command == "/exit":
            return False
        if command == "/help":
            self._print(HELP_TEXT)
        elif command == "/paste":
            def _paste_lines() -> Iterator[str]:
                while True:
                    try:
                        yield input_fn("paste > ")
                    except EOFError:
                        return
            self.paste(_paste_lines())
        elif command == "/load":
            if not arg:
                self._print("Usage: /load <path>")
            else:
                self.load(arg)
        elif command == "/search":
            if not arg:
                self._print("Usage: /search <query>")
            else:
                self.search(arg)  # streamed by the runner; do not re-print
        elif command == "/summarize":
            self.summarize()
        elif command == "/save":
            self.save(arg or None)
        elif command == "/clear":
            self.clear()
        else:
            self._print(f"Unknown command {command!r}. Type /help.")
        return True

    def run_loop(self, input_fn: Callable[[str], str] = input) -> None:
        self._print(f"Active research with {DEFAULT_LLM_MODEL} — {DEFAULT_LLM_BASE_URL}")
        self._print(HELP_TEXT)
        while True:
            try:
                line = input_fn("research > ")
            except EOFError:
                break
            if not self.handle_line(line, input_fn=input_fn):
                break


def main() -> None:
    try:
        from agno.tracing import setup_tracing

        agent_db = SqliteDb(db_file="tmp/active_research.db")
        setup_tracing(db=agent_db, batch_processing=False)
    except Exception as exc:  # tracing is best-effort, like the other demos
        print(f"Tracing disabled ({exc})")

    agent = build_agent()
    notes_dir = Path(__file__).resolve().parent / "notes"
    session = ActiveResearchSession(
        runner=lambda prompt, session_id: run_streaming(agent, prompt, session_id),
        notes_dir=notes_dir,
    )
    session.run_loop()


if __name__ == "__main__":
    main()
