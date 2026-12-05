"""
Agno agent to get the latest news from Hacker News, backed by an MLX LLM via an
OpenAI-compatible server.

Start the oMLX server first, then run from the agents/ directory:

    uv run python -m agno_sdk.demos.hackernews_agent

Agent demonstrates:
* use of system prompt via instructions variable
* use of tools (HackerNewsTools)
* use of SqliteDb to store context
* use of add_datetime_to_context=True to add the datetime to the context
* use of markdown=True to print the response in markdown format
* use of OpenTelemetry tracing for tool call visibility

Example prompts to try:
- "Trending startups and products."
- "What are the top stories on Hacker News right now?"
- "Summarize the discussion around AI agents this week"

[Tracing Output]
Traces are stored in `tmp/agents.db`. View them with:

    uv run python -m agno_sdk.view_agent_db agno_sdk/tmp/agents.db traces
"""

import uuid

from agno.agent import Agent, RunOutput
from agno.db.sqlite import SqliteDb
from agno.models.openai.like import OpenAILike
from agno.tools.hackernews import HackerNewsTools
from agno.utils.pprint import pprint_run_response
from ..config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY

# Tracing
from agno.tracing import setup_tracing

instructions = """\
Write a report on the topic. Output only the report.\
"""

model = OpenAILike(
    id=DEFAULT_LLM_MODEL,
    base_url=DEFAULT_LLM_BASE_URL,
    temperature=DEFAULT_LLM_TEMPERATURE,
    api_key=DEFAULT_LLM_API_KEY,
)
agent_db = SqliteDb(db_file="tmp/agents.db")
hackernews_agent = Agent(
    name="Hacker News Agent",
    model=model,
    instructions=instructions,
    tools=[HackerNewsTools(all=True)],
    db=agent_db,
    add_datetime_to_context=True,
    add_history_to_context=True,
    num_history_runs=5,
    markdown=True,
)


if __name__ == "__main__":
    # -- Tracing Setup --
    # Needs: uv add openinference-instrumentation-agno (pulls opentelemetry too)
    try:
        setup_tracing(db=agent_db, batch_processing=False)
        tracing_status = 'enabled — spans stored in ' + agent_db.db_file
    except ImportError as exc:
        tracing_status = f'DISABLED (missing package: {exc})'
    except Exception as exc:
        tracing_status = f'DISABLED (setup failed: {exc})'
    # ---------------------------------

    print('\n'+"="*60+'\n')
    print(f"Chat for Hacker News with {DEFAULT_LLM_MODEL} until entering an empty question")
    print(f"Base URL: {DEFAULT_LLM_BASE_URL}")
    print(f'\n[Tracing: {tracing_status}]\n')
    print('Example of question: Trending startups and products.')
    print('\tWhat are the top stories on Hacker News right now?')
    print("\tSummarize the discussion around AI agents this week")
    done = False
    session_id = str(uuid.uuid4())
    agent = hackernews_agent
    while not done:
        print("Question >:")
        question = input()
        if not question or 'bye' in question:
            done = True
        else:
            # use session id to avoid loading old info from tmp/agents.db
            response: RunOutput = agent.run(question, session_id=session_id)
            pprint_run_response(response, markdown=True)
            print("\n\n")
