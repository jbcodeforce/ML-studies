"""
Agno agent to get last news from different search engines for Apache Flink.
Use OpenAILike for local inference.

Updated 10/04/2026

Uses stream=True and prints the content events as they arrive (no pprint), so tokens
show up progressively instead of after the full run.
"""
import json
import uuid
from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai.like import OpenAILike
from agno.tools.websearch import WebSearchTools
from ..config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY
from agno.run.agent import RunEvent
from agno.tracing import setup_tracing
from agno.tools.parallel import ParallelTools

MAX_SEARCH_ATTEMPTS = 5

instructions = """
Search the web to find accurate and up-to-date information about Apache Flink.
Consult the release note: 
Blog: https://flink.apache.org/posts/
Flink Agent: https://nightlies.apache.org/flink/flink-agents-docs-latest/
Project wiki: https://cwiki.apache.org/confluence/spaces/FLINK/pages/44302796/Apache+Flink+Home 
"""


model = OpenAILike(
    id=DEFAULT_LLM_MODEL,
    base_url=DEFAULT_LLM_BASE_URL,
    temperature=DEFAULT_LLM_TEMPERATURE,
    api_key=DEFAULT_LLM_API_KEY,
)
agent_db = SqliteDb(db_file="tmp/agents.db")
_agent = Agent(
    name="Apache Flink Search",
    model=model,
    instructions=instructions,
    tools=[WebSearchTools(
        backend="google",
        fixed_max_results=3,
        ),
        ParallelTools(
        max_results=10,
        include_domains=["techcrunch.com", "flink.apache.com"]
        )
        ],
    db=agent_db,
    # hard cap: the 6th tool call is not executed, the model gets a "limit reached" error
    tool_call_limit=MAX_SEARCH_ATTEMPTS,
    add_datetime_to_context=True,
    add_history_to_context=True,
    num_history_runs=5,
    markdown=True,
)


def _has_results(tool) -> bool:
    """True if a completed tool call returned usable search results (not an error or an empty list)."""
    if tool.tool_call_error or not tool.result:
        return False
    try:
        data = json.loads(tool.result)
    except ValueError:
        return True
    return bool(data) and not (isinstance(data, dict) and data.get("error"))


def ask(agent: Agent, question: str, session_id: str) -> bool:
    """
    Stream the answer to the console. Stop after MAX_SEARCH_ATTEMPTS searches that all
    returned nothing, instead of letting the LLM keep retrying (or answer from memory).
    Returns False if nothing relevant was found.
    """
    attempts = 0
    found = False
    # stream=True returns an iterator of events; print each content delta as it arrives.
    # stream_events=True also emits the intermediate events (tool calls, errors).
    for event in agent.run(question, session_id=session_id, stream=True, stream_events=True):
        if event.event == RunEvent.tool_call_started:
            print(f"\n[tool: {event.tool.tool_name}({event.tool.tool_args})]", flush=True)
        elif event.event == RunEvent.tool_call_completed:
            attempts += 1
            found = found or _has_results(event.tool)
            if attempts >= MAX_SEARCH_ATTEMPTS and not found:
                print(f"\n\nCould not find relevant information after {attempts} search attempts.", flush=True)
                return False
        elif event.event == RunEvent.run_content and event.content:
            print(event.content, end="", flush=True)
        elif event.event == RunEvent.run_error:
            print(f"\n[error: {event.content}]", flush=True)
    return True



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
    print(f"Chat for web searchwith {DEFAULT_LLM_MODEL} until entering an empty question")
    print(f"Base URL: {DEFAULT_LLM_BASE_URL}")
    print('Example of question: What are the latest information of Apache Flink and vendors like Ververica, Cloudera, or Confluent.')
    done = False
    session_id = str(uuid.uuid4())
    while not done:
        print("Question >:")
        question = input()
        if not question or 'bye' in question:
            done = True
        else:
            ask(_agent, question, session_id)
            print("\n\n")