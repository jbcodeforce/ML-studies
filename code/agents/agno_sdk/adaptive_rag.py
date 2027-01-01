"""
Adaptive RAG, a router sends the question to the
vector store or to web search, retrieved documents are graded for relevance,
the question is rewritten and re-retrieved when nothing is relevant, and a
generated answer is graded for hallucination and for actually answering the
question before it is accepted.

Agno has no first-class cyclic graph, so the edges are kept as an explicit
bounded loop in :class:`AdaptiveRag`, while every node is an Agno ``Agent``
with a structured ``output_schema`` (router and the three graders) or a plain
text agent (generator, question rewriter). Retrieval goes through Agno
``Knowledge``, web search uses ``DuckDuckGoTools``.

Mapping from the LangGraph graph::

    route_question          -> AdaptiveRag.route_question (router Agent)
    retrieve                -> AdaptiveRag.retrieve (Knowledge.search)
    web_search              -> AdaptiveRag.web_search (DuckDuckGoTools)
    grade_documents         -> AdaptiveRag.grade_documents (retrieval grader)
    transform_query         -> AdaptiveRag.transform_query (rewriter Agent)
    generate                -> AdaptiveRag.generate (generation Agent)
    grade_generation_...    -> AdaptiveRag.grade_generation (two graders)

* ``AdaptiveRag.run`` caps the transform/regenerate cycles at
  ``max_iterations`` (default 3) and returns ``useful=False`` when the cap
  is hit.
* The vector store is built with the oMLX embedder from ``config`` and
  ``Knowledge.insert``
* ``binary_score`` is ``Literal["yes", "no"]``.

Run from the ``agents/`` directory (LLM + embedder served by oMLX, see
``start_omlx.sh`` and ``agno_sdk/config.py``)::

    uv run python -m agno_sdk.adaptive_rag --question "how does agent memory work?"
    uv run python -m agno_sdk.adaptive_rag --rebuild   # rebuild the corpus first
    uv run python -m agno_sdk.adaptive_rag             # REPL

The corpus (three Lilian Weng posts) is fetched and chunked on first run
when ``agent_domain_store/`` does not exist, mirroring the original.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping

from pydantic import BaseModel, Field

try:
    # Run as a module (from agents/): uv run python -m agno_sdk.adaptive_rag
    from .config import (
        DEFAULT_LLM_API_KEY,
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        EMBEDDER_BASE_URL,
        EMBEDDER_MODEL,
    )
except ImportError:  # Run as a bare script: uv run python agno_sdk/adaptive_rag.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agno_sdk.config import (  # type: ignore[no-redef]
        DEFAULT_LLM_API_KEY,
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        EMBEDDER_BASE_URL,
        EMBEDDER_MODEL,
    )

from agno.agent import Agent
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.models.openai.like import OpenAILike
from agno.vectordb.chroma import ChromaDb

DOMAIN_VS_PATH = Path(__file__).resolve().parent / "agent_domain_store"
COLLECTION_NAME = "agentic_corpus"
EMBEDDER_DIMENSIONS = int(os.getenv("EMBEDDER_DIMENSIONS", "384"))
CHUNK_SIZE = 500  # original: RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
MAX_RETRIEVED_DOCUMENTS = 4
MAX_ITERATIONS = int(os.getenv("ADAPTIVE_RAG_MAX_ITERATIONS", "3"))
WEB_SEARCH_RESULTS = 3

CORPUS_URLS = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

__all__ = [
    "BinaryGrade",
    "RouteQuery",
    "AdaptiveRag",
    "AdaptiveRagResult",
    "build_adaptive_rag",
    "build_knowledge_base",
    "build_rag_content",
    "build_agents",
    "chunk_text",
    "fetch_text",
    "html_to_text",
    "main",
    "parse_args",
]


# ---------------------------------------------------------------------------
# Structured outputs (the original's LangChain BaseModels)
# ---------------------------------------------------------------------------
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: str = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


class BinaryGrade(BaseModel):
    """Binary score: 'yes' or 'no'."""

    binary_score: str = Field(description="Binary score: 'yes' or 'no'.")


# ---------------------------------------------------------------------------
# Agents (one per LangGraph node that talks to an LLM)
# ---------------------------------------------------------------------------
def build_model(temperature: float = 0.0) -> OpenAILike:
    return OpenAILike(
        id=DEFAULT_LLM_MODEL,
        base_url=DEFAULT_LLM_BASE_URL,
        temperature=temperature,
        api_key=DEFAULT_LLM_API_KEY,
    )


def _structured_agent(name: str, instructions: str, schema: type[BaseModel]) -> Agent:
    return Agent(name=name, model=build_model(), instructions=instructions,
                 output_schema=schema, markdown=False)


def build_router_agent() -> Agent:
    return _structured_agent(
        "Router",
        """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. Otherwise, use web-search.
Answer with datasource exactly "vectorstore" or "web_search".""",
        RouteQuery,
    )


def build_generation_agent() -> Agent:
    return Agent(
        name="Generation",
        model=build_model(),
        instructions="""Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't make up an answer.
Use three sentences maximum and keep the answer concise.""",
        markdown=False,
    )


def build_retrieval_grader() -> Agent:
    return _structured_agent(
        "Retrieval Grader",
        """You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
Give a binary score 'yes' or 'no'.""",
        BinaryGrade,
    )


def build_answer_grader() -> Agent:
    return _structured_agent(
        "Answer Grader",
        """You are a grader assessing whether an answer addresses / resolves a question.
Give a binary score 'yes' or 'no'. 'Yes' means that the answer resolves the question.""",
        BinaryGrade,
    )


def build_hallucination_grader() -> Agent:
    return _structured_agent(
        "Hallucination Grader",
        """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts.
Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts.""",
        BinaryGrade,
    )


def build_question_rewriter() -> Agent:
    return Agent(
        name="Question Rewriter",
        model=build_model(),
        instructions="""You are a question re-writer that converts an input question to a better version
that is optimized for vectorstore retrieval. Look at the input and try to reason about the
underlying semantic intent / meaning. Return only the improved question.""",
        markdown=False,
    )


def build_agents() -> dict[str, Agent]:
    """All role agents, keyed by node name (as used by AdaptiveRag)."""
    return {
        "router": build_router_agent(),
        "generation": build_generation_agent(),
        "retrieval_grader": build_retrieval_grader(),
        "answer_grader": build_answer_grader(),
        "hallucination_grader": build_hallucination_grader(),
        "question_rewriter": build_question_rewriter(),
    }


# ---------------------------------------------------------------------------
# Knowledge base (vector store) and corpus preparation
# ---------------------------------------------------------------------------
def build_knowledge_base(store_path: Path = DOMAIN_VS_PATH) -> Knowledge:
    """Chroma-backed Knowledge, embedded through the oMLX embedder in .env."""
    if not EMBEDDER_MODEL:
        raise RuntimeError("EMBEDDER_MODEL is not set: add it to the .env file (see ML_ENV_FILE)")
    embedder = OpenAIEmbedder(
        id=EMBEDDER_MODEL,
        base_url=EMBEDDER_BASE_URL,
        api_key=DEFAULT_LLM_API_KEY,
        dimensions=EMBEDDER_DIMENSIONS,
    )
    vector_db = ChromaDb(collection=COLLECTION_NAME, path=str(store_path), embedder=embedder)
    return Knowledge(vector_db=vector_db)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str]]) -> None:
        if tag in {"script", "style", "nav", "footer", "header"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "footer", "header"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def fetch_text(url: str, timeout: int = 30) -> str:
    """Fetch a URL and return its main text (replaces langchain's WebBaseLoader)."""
    request = urllib.request.Request(url, headers={"User-Agent": "ML-studies adaptive_rag"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return html_to_text(response.read().decode("utf-8", errors="ignore"))


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Character chunks of at most ``chunk_size``, cut on word boundaries (overlap 0)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end + 1
    return chunks


def build_rag_content(
    knowledge: Knowledge,
    urls: list[str] = CORPUS_URLS,
    fetch: Callable[[str], str] = fetch_text,
) -> int:
    """Fetch, chunk and insert the corpus. Returns the number of chunks stored."""
    print("---- BUILD CORPUS CONTENT -----")
    stored = 0
    for url in urls:
        for index, chunk in enumerate(chunk_text(fetch(url))):
            knowledge.insert(
                name=f"{re.sub(r'[^a-z0-9]+', '-', url.lower()).strip('-')}-{index}",
                text_content=chunk,
                metadata={"url": url, "chunk": index},
            )
            stored += 1
    return stored


def duckduckgo_web_search(question: str, max_results: int = WEB_SEARCH_RESULTS) -> list[str]:
    """Web search via DuckDuckGoTools (replaces TavilySearchResults, needs no API key)."""
    from agno.tools.duckduckgo import DuckDuckGoTools

    raw = DuckDuckGoTools(backend="auto", fixed_max_results=max_results).web_search(
        query=question, max_results=max_results
    )
    try:
        results = json.loads(raw)
    except (TypeError, ValueError):
        return [raw] if raw else []
    if not isinstance(results, list):
        return []
    documents: list[str] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        text = " ".join(str(result.get(key, "")).strip() for key in ("title", "body", "href"))
        if text.strip():
            documents.append(text.strip())
    return documents


# ---------------------------------------------------------------------------
# The state machine (LangGraph StateGraph -> explicit bounded loop)
# ---------------------------------------------------------------------------
@dataclass
class AdaptiveRagState:
    question: str
    generation: str = ""
    documents: list[str] = field(default_factory=list)


@dataclass
class AdaptiveRagResult:
    question: str
    generation: str
    documents: list[str]
    route: str  # "vectorstore" or "web_search"
    iterations: int
    useful: bool  # True when generation passed both graders


WebSearch = Callable[[str], list[str]]


class AdaptiveRag:
    """Route -> retrieve/grade -> generate -> grade, with bounded retries.

    ``agents`` maps node names ("router", "generation", ...) to anything with
    an Agno-like ``run(prompt)`` returning an object with ``.content`` — real
    ``Agent``s in production, fakes in tests. ``knowledge`` is an Agno
    ``Knowledge``; ``web_search`` maps a question to document strings.
    """

    def __init__(
        self,
        agents: Mapping[str, Any],
        knowledge: Knowledge | None = None,
        web_search: WebSearch | None = None,
        max_iterations: int = MAX_ITERATIONS,
        max_results: int = MAX_RETRIEVED_DOCUMENTS,
    ) -> None:
        self.agents = dict(agents)
        self.knowledge = knowledge
        self.web_search = web_search or duckduckgo_web_search
        self.max_iterations = max_iterations
        self.max_results = max_results

    # -- LLM helpers -----------------------------------------------------
    def _run(self, name: str, prompt: str) -> Any:
        response = self.agents[name].run(prompt)
        return getattr(response, "content", response)

    def _structured(self, name: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        content = self._run(name, prompt)
        if isinstance(content, schema):
            return content
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except ValueError as exc:
                raise RuntimeError(f"{name} returned non-JSON output: {content!r}") from exc
        if isinstance(content, dict):
            return schema.model_validate(content)
        raise RuntimeError(f"{name} returned unexpected output: {content!r}")

    def _text(self, name: str, prompt: str) -> str:
        content = self._run(name, prompt)
        return content.strip() if isinstance(content, str) else str(content)

    @staticmethod
    def _is_yes(grade: BinaryGrade) -> bool:
        return grade.binary_score.strip().lower() == "yes"

    # -- Graph nodes -----------------------------------------------------
    def route_question(self, state: AdaptiveRagState) -> str:
        print("---ROUTE QUESTION---")
        route = self._structured(
            "router",
            f"Question: {state.question}",
            RouteQuery,
        )
        datasource = route.datasource.strip().lower()
        if datasource not in ("vectorstore", "web_search"):
            raise ValueError(f"router returned unknown datasource: {route.datasource!r}")
        print(f"---ROUTE QUESTION TO {datasource.upper().replace('_', ' ')}---")
        return datasource

    def retrieve(self, state: AdaptiveRagState) -> None:
        print("---RETRIEVE---")
        if self.knowledge is None:
            raise RuntimeError("vectorstore route requires a Knowledge base")
        state.documents = [
            document.content for document in self.knowledge.search(state.question, max_results=self.max_results)
        ]

    def web_search_node(self, state: AdaptiveRagState) -> None:
        print("---WEB SEARCH---")
        state.documents = self.web_search(state.question)

    def grade_documents(self, state: AdaptiveRagState) -> None:
        print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
        kept: list[str] = []
        for document in state.documents:
            grade = self._structured(
                "retrieval_grader",
                f"Retrieved document:\n\n{document}\n\nUser question: {state.question}",
                BinaryGrade,
            )
            if self._is_yes(grade):
                print("---GRADE: DOCUMENT RELEVANT---")
                kept.append(document)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
        state.documents = kept

    def transform_query(self, state: AdaptiveRagState) -> None:
        print("---TRANSFORM QUERY---")
        state.question = self._text(
            "question_rewriter",
            f"Here is the initial question:\n\n{state.question}\nFormulate an improved question.",
        )

    def generate(self, state: AdaptiveRagState) -> None:
        print("---GENERATE---")
        state.generation = self._text(
            "generation",
            f"Context:\n\n{chr(10).join(state.documents)}\n\nQuestion: {state.question}",
        )

    def grade_generation(self, state: AdaptiveRagState) -> str:
        """'useful' | 'not supported' (regenerate) | 'not useful' (rewrite + retrieve)."""
        print("---CHECK HALLUCINATIONS---")
        grounded = self._structured(
            "hallucination_grader",
            f"Set of facts:\n\n{chr(10).join(state.documents)}\n\nLLM generation: {state.generation}",
            BinaryGrade,
        )
        if not self._is_yes(grounded):
            print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
            return "not supported"
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        addresses = self._structured(
            "answer_grader",
            f"User question:\n\n{state.question}\n\nLLM generation: {state.generation}",
            BinaryGrade,
        )
        if self._is_yes(addresses):
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
        return "not useful"

    # -- Execution -------------------------------------------------------
    def run(self, question: str) -> AdaptiveRagResult:
        state = AdaptiveRagState(question=question)
        route = self.route_question(state)
        iterations = 0

        if route == "web_search":
            self.web_search_node(state)
        else:
            self.retrieve(state)
            self.grade_documents(state)
            while not state.documents and iterations < self.max_iterations:
                iterations += 1
                print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, TRANSFORM QUERY---")
                self.transform_query(state)
                self.retrieve(state)
                self.grade_documents(state)

        self.generate(state)
        while iterations < self.max_iterations:
            verdict = self.grade_generation(state)
            if verdict == "useful":
                return self._result(state, route, iterations, useful=True)
            iterations += 1
            if verdict == "not supported":
                self.generate(state)  # regenerate from the same documents
            else:  # "not useful": rewrite, re-retrieve, re-grade, regenerate
                self.transform_query(state)
                self.retrieve(state)
                self.grade_documents(state)
                self.generate(state)
        print(f"---MAX ITERATIONS ({self.max_iterations}) REACHED, RETURNING LAST GENERATION---")
        return self._result(state, route, iterations, useful=False)

    @staticmethod
    def _result(state: AdaptiveRagState, route: str, iterations: int, useful: bool) -> AdaptiveRagResult:
        return AdaptiveRagResult(
            question=state.question,
            generation=state.generation,
            documents=list(state.documents),
            route=route,
            iterations=iterations,
            useful=useful,
        )


def build_adaptive_rag(store_path: Path = DOMAIN_VS_PATH, **kwargs: Any) -> AdaptiveRag:
    """Wire real Agno agents + Knowledge. Does not fetch the corpus (see main)."""
    return AdaptiveRag(build_agents(), knowledge=build_knowledge_base(store_path), **kwargs)


def _answer(rag: AdaptiveRag, question: str) -> None:
    result = rag.run(question)
    print(f"\n[route={result.route} iterations={result.iterations} useful={result.useful}]")
    print(result.generation)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive RAG (Agno port of langgraph/adaptive_rag.py)")
    parser.add_argument("--question", help="Single question; without it, run interactively.")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--store", type=Path, default=DOMAIN_VS_PATH)
    parser.add_argument("--rebuild", action="store_true", help="Re-fetch and re-index the corpus first.")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rebuild or not args.store.exists():
        knowledge = build_knowledge_base(args.store)
        build_rag_content(knowledge)
    rag = build_adaptive_rag(args.store, max_iterations=args.max_iterations)

    questions = [args.question] if args.question else None
    if questions is None:
        print(f"Adaptive RAG ({DEFAULT_LLM_MODEL}) — empty question or 'bye' to quit")
        while True:
            try:
                question = input("Question >: ")
            except EOFError:
                break
            if not question.strip() or "bye" in question.lower():
                break
            questions = [question]
            _answer(rag, question)
    else:
        _answer(rag, questions[0])
    return 0





if __name__ == "__main__":
    raise SystemExit(main())
