"""
Advanced agentic RAG built from the agno cookbook, backed by an MLX LLM via an
OpenAI-compatible server and a Qdrant vector store.

Start the oMLX server (LLM and embedder, EMBEDDER_MODEL in .env) and Qdrant (see
start_qdrant.sh), load the documents with prepare_vs.py, then run from the agents/ directory:

    uv run python -m agno_sdk.knowledge.omlx_adv_rag

Agent demonstrates:
* use of system prompt via the instructions variable
* use of agentic RAG: the agent decides when to search the knowledge base (search_knowledge=True)
* use of agentic knowledge filters on the document metadata (topics)
* use of SqliteDb to store context
* use of stream=True to print the response as it is generated
* use of OpenTelemetry tracing for tool call visibility

Example prompts to try:
- "What is Newton's first law?"
- "Summarize the introduction chapter"
"""

import uuid

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai.like import OpenAILike
from agno.run.agent import RunEvent
from agno.tracing import setup_tracing

from ..config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY
from .prepare_vs import prepare_knowledge_base

instructions = """\
Always search your knowledge base before answering.
Include sources in your response.
If the knowledge base has nothing relevant, say so instead of answering from memory.\
"""

model = OpenAILike(
    id=DEFAULT_LLM_MODEL,
    base_url=DEFAULT_LLM_BASE_URL,
    temperature=DEFAULT_LLM_TEMPERATURE,
    api_key=DEFAULT_LLM_API_KEY,
)
agent_db = SqliteDb(db_file="tmp/agents.db")
knowledge_base = prepare_knowledge_base()
rag_agent = Agent(
    name="Knowledge Agent",
    model=model,
    instructions=instructions,
    knowledge=knowledge_base,
    search_knowledge=True,
    enable_agentic_knowledge_filters=True,
    db=agent_db,
    add_datetime_to_context=True,
    add_history_to_context=True,
    num_history_runs=5,
    markdown=True,
)


def ask(agent: Agent, question: str, session_id: str) -> None:
    """
    Stream the answer to the console, with a marker for each knowledge search.
    """
    for event in agent.run(question, session_id=session_id, stream=True, stream_events=True):
        if event.event == RunEvent.tool_call_started:
            print(f"\n[tool: {event.tool.tool_name}({event.tool.tool_args})]", flush=True)
        elif event.event == RunEvent.run_content and event.content:
            print(event.content, end="", flush=True)
        elif event.event == RunEvent.run_error:
            print(f"\n[error: {event.content}]", flush=True)


if __name__ == "__main__":
    # -- Tracing Setup --
    try:
        setup_tracing(db=agent_db, batch_processing=False)
        tracing_status = 'enabled — spans stored in ' + agent_db.db_file
    except ImportError as exc:
        tracing_status = f'DISABLED (missing package: {exc})'
    except Exception as exc:
        tracing_status = f'DISABLED (setup failed: {exc})'
    # ---------------------------------

    print('\n'+"="*60+'\n')
    print(f"Chat with the knowledge base using {DEFAULT_LLM_MODEL} until entering an empty question")
    print(f"Base URL: {DEFAULT_LLM_BASE_URL}")
    print(f'\n[Tracing: {tracing_status}]\n')
    print('Example of question: What is Newton\'s first law?')
    done = False
    session_id = str(uuid.uuid4())
    while not done:
        print("Question >:")
        question = input()
        if not question or 'bye' in question:
            done = True
        else:
            ask(rag_agent, question, session_id)
            print("\n\n")
