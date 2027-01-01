"""Unit tests for adaptive_rag (Agno port of langgraph/adaptive_rag.py).

Every LLM call goes through a fake agent and retrieval through a fake
Knowledge, so no oMLX server, embedder, or network access is required.

Run from code/agents/agno_sdk::

    uv run python -m pytest tests/test_adaptive_rag.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agno.knowledge.document.base import Document  # noqa: E402

from adaptive_rag import (  # noqa: E402
    AdaptiveRag,
    BinaryGrade,
    RouteQuery,
    build_rag_content,
    chunk_text,
    html_to_text,
    parse_args,
)


class FakeAgent:
    """Records prompts; returns scripted `.content` values in order."""

    def __init__(self, script: list[Any] | Callable[[str], Any] | Any) -> None:
        self._script = script
        self.prompts: list[str] = []

    def run(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if callable(self._script):
            content = self._script(prompt)
        elif isinstance(self._script, list):
            content = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        else:
            content = self._script
        return SimpleNamespace(content=content)


class FakeKnowledge:
    def __init__(self, docs: list[str]) -> None:
        self.docs = list(docs)
        self.queries: list[str] = []
        self.inserted: list[tuple[str, str, dict[str, Any]]] = []

    def search(self, query: str, max_results: int | None = None) -> list[Document]:
        self.queries.append(query)
        docs = self.docs[:max_results] if max_results else self.docs
        return [Document(content=text) for text in docs]

    def insert(self, name: str, text_content: str, metadata: dict[str, Any]) -> None:
        self.inserted.append((name, text_content, metadata))


def default_agents() -> dict[str, FakeAgent]:
    return {
        "router": FakeAgent(RouteQuery(datasource="vectorstore")),
        "generation": FakeAgent("Grounded answer."),
        "retrieval_grader": FakeAgent(BinaryGrade(binary_score="yes")),
        "answer_grader": FakeAgent(BinaryGrade(binary_score="yes")),
        "hallucination_grader": FakeAgent(BinaryGrade(binary_score="yes")),
        "question_rewriter": FakeAgent("rewritten question"),
    }


def make_rag(**overrides: Any) -> AdaptiveRag:
    overrides.setdefault("agents", default_agents())
    overrides.setdefault("knowledge", FakeKnowledge(["relevant doc"]))
    overrides.setdefault("web_search", lambda question: ["web doc"])
    return AdaptiveRag(**overrides)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def test_chunk_text_respects_size_and_word_boundaries() -> None:
    text = "word " * 30
    chunks = chunk_text(text, chunk_size=20)
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunk_text_short_text_is_one_chunk() -> None:
    assert chunk_text("short", chunk_size=500) == ["short"]
    assert chunk_text("") == []
    with pytest.raises(ValueError):
        chunk_text("x", chunk_size=0)


def test_html_to_text_drops_script_and_style() -> None:
    html = "<p>Hello <b>world</b></p><script>var x = 1;</script><style>.a{}</style>"
    assert html_to_text(html) == "Hello world"


def test_parse_args_defaults_and_question() -> None:
    assert parse_args([]).question is None
    args = parse_args(["--question", "hi", "--max-iterations", "2"])
    assert (args.question, args.max_iterations) == ("hi", 2)


def test_build_rag_content_fetches_chunks_and_inserts() -> None:
    knowledge = FakeKnowledge([])
    count = build_rag_content(
        knowledge,
        urls=["https://example.com/post"],
        fetch=lambda url: "alpha " * 200,  # > CHUNK_SIZE (500 chars)
    )
    assert count >= 2
    assert all(name.startswith("https-example-com-post-") for name, _, _ in knowledge.inserted)
    assert all(metadata["url"] == "https://example.com/post" for _, _, metadata in knowledge.inserted)


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def test_vectorstore_route_retrieves_grades_and_answers() -> None:
    rag = make_rag()
    result = rag.run("how do agents work?")
    assert result.route == "vectorstore"
    assert result.generation == "Grounded answer."
    assert result.documents == ["relevant doc"]
    assert result.useful is True
    assert result.iterations == 0


def test_web_search_route_skips_vectorstore() -> None:
    rag = make_rag(agents={**default_agents(), "router": FakeAgent(RouteQuery(datasource="web_search"))})
    result = rag.run("latest news?")
    assert result.route == "web_search"
    assert result.documents == ["web doc"]
    assert result.useful is True


def test_unknown_datasource_is_rejected() -> None:
    rag = make_rag(agents={**default_agents(), "router": FakeAgent(RouteQuery(datasource="chroma"))})
    with pytest.raises(ValueError, match="unknown datasource"):
        rag.run("anything")


def test_json_string_structured_output_is_parsed() -> None:
    agents = default_agents()
    agents["router"] = FakeAgent('{"datasource": "vectorstore"}')
    agents["retrieval_grader"] = FakeAgent('{"binary_score": "Yes"}')
    assert make_rag(agents=agents).run("q").useful is True


def test_vectorstore_route_without_knowledge_raises() -> None:
    with pytest.raises(RuntimeError, match="requires a Knowledge"):
        make_rag(knowledge=None).run("q")


# ---------------------------------------------------------------------------
# Retrieval grading / query transform loop
# ---------------------------------------------------------------------------
def test_irrelevant_documents_trigger_rewrite_and_reretrieve() -> None:
    knowledge = FakeKnowledge([])
    knowledge.docs = []  # first retrieval: nothing
    agents = default_agents()
    agents["retrieval_grader"] = FakeAgent(BinaryGrade(binary_score="yes"))
    rag = make_rag(agents=agents, knowledge=knowledge)
    # Second search returns a document after the rewrite.
    original_search = knowledge.search
    calls = {"n": 0}

    def search(query: str, max_results: int | None = None) -> list[Document]:
        calls["n"] += 1
        knowledge.docs = ["relevant doc"] if calls["n"] > 1 else []
        return original_search(query, max_results=max_results)

    knowledge.search = search  # type: ignore[method-assign]
    result = rag.run("initial question")
    assert result.documents == ["relevant doc"]
    assert result.question == "rewritten question"
    assert result.iterations == 1
    assert knowledge.queries[1] == "rewritten question"


def test_per_document_grading_filters_irrelevant_docs() -> None:
    agents = default_agents()
    agents["retrieval_grader"] = FakeAgent(
        [BinaryGrade(binary_score="yes"), BinaryGrade(binary_score="no")]
    )
    result = make_rag(agents=agents, knowledge=FakeKnowledge(["good", "bad"])).run("q")
    assert result.documents == ["good"]


# ---------------------------------------------------------------------------
# Generation grading
# ---------------------------------------------------------------------------
def test_hallucinated_generation_is_regenerated() -> None:
    agents = default_agents()
    agents["generation"] = FakeAgent(["hallucinated", "Grounded answer."])
    agents["hallucination_grader"] = FakeAgent(
        [BinaryGrade(binary_score="no"), BinaryGrade(binary_score="yes")]
    )
    result = make_rag(agents=agents).run("q")
    assert result.generation == "Grounded answer."
    assert result.useful is True
    assert result.iterations == 1


def test_unhelpful_generation_triggers_rewrite_and_retrieval() -> None:
    agents = default_agents()
    agents["answer_grader"] = FakeAgent(
        [BinaryGrade(binary_score="no"), BinaryGrade(binary_score="yes")]
    )
    result = make_rag(agents=agents).run("q")
    assert result.useful is True
    assert result.question == "rewritten question"
    assert result.iterations == 1


def test_iteration_cap_returns_last_generation_as_not_useful() -> None:
    agents = default_agents()
    agents["hallucination_grader"] = FakeAgent(BinaryGrade(binary_score="no"))
    result = make_rag(agents=agents, max_iterations=2).run("q")
    assert result.useful is False
    assert result.iterations == 2
