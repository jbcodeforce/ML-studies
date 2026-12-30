"""
Agno agent backed by an MLX LLM via an OpenAI-compatible server.

Start the oMLX server first  or MLX (uv run mlx_lm.server --model  mistralai/Mistral-7B-Instruct-v0.3  --port 1337), then run
this agent. 

Agent demonstrates:
* use of system prompt via instructions variable
* use of tools
* use of SqliteDb to store context
* use of BaseModel to define the structured output
* use of add_datetime_to_context=True to add the datetime to the context
* use of markdown=True to print the response in markdown format
* use of OpenTelemetry tracing for tool call visibility

Example prompts to try:
- "What's the current price of AAPL?"
- "Compare NVDA and AMD — which looks stronger?"
- "Give me a quick investment brief on Microsoft"
- "What's Tesla's P/E ratio and how does it compare to the industry?"
- "Show me the key metrics for the FAANG stocks"

[Tracing Output]
After the agent runs, traces are stored in `tmp/agents.db`. View them with:

    from agno.db.sqlite import SqliteDb
    db = SqliteDb(db_file="tmp/agents.db")

    # All traces
    for t in db.get_traces():
        print(t.name, t.start_time, t.total_spans, t.error_count)

    # Spans for a specific trace
    for s in db.get_spans(trace_id="00..."):
        print(s.name, s.span_kind, s.status_code)
"""

import sys
import uuid
from pathlib import Path

from agno.agent import Agent
from agno.models.openai.like import OpenAILike
from agno.db.sqlite import SqliteDb
from agno.tools.yfinance import YFinanceTools
from pydantic import BaseModel, Field

try:
    # Run as a module (from code/ or agents/):
    #   uv run python -m agents.agno_sdk.quickstart.first_mlx_agent_with_tool
    #   uv run python -m agno_sdk.quickstart.first_mlx_agent_with_tool
    from ..config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY
except ImportError:
    # Run as a bare script (e.g. uv run python agents/agno_sdk/quickstart/first_mlx_agent_with_tool.py):
    # __package__ is None, so fall back to an absolute import via the agents/ dir.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from agno_sdk.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY

# Tracing
from agno.tracing import setup_tracing

instructions = """\
You are a Finance Agent — a data-driven analyst who retrieves market data,
computes key ratios, and produces concise, decision-ready insights.

## Workflow

1. Retrieve
   - Fetch: price, change %, market cap, P/E, EPS, 52-week range
   - For comparisons, pull the same fields for each ticker

2. Analyze
   - Compute ratios (P/E, P/S, margins) when not already provided
   - Key drivers and risks — 2-3 bullets max
   - Facts only, no speculation

3. Recommend
   - Based on the data, provide a clear recommendation
   - Be decisive but note this is not personalized advice

## Rules

- Source: Yahoo Finance. Always note the timestamp.
- Missing data? Say "N/A" and move on.
- Recommendation must be one of: Strong Buy, Buy, Hold, Sell, Strong Sell\
"""

class StockAnalysis(BaseModel):
    """Structured output for stock analysis."""

    ticker: str = Field(..., description="Stock ticker symbol (e.g., NVDA)")
    company_name: str = Field(..., description="Full company name")
    current_price: float = Field(..., description="Current stock price in USD")
    market_cap: str = Field(..., description="Market cap (e.g., '3.2T' or '150B')")
    pe_ratio: float | None = Field(None, description="P/E ratio, if available")
    week_52_high: float = Field(..., description="52-week high price")
    week_52_low: float = Field(..., description="52-week low price")
    summary: str = Field(..., description="One-line summary of the stock")
    key_drivers: list[str] = Field(..., description="2-3 key growth drivers")
    key_risks: list[str] = Field(..., description="2-3 key risks")
    recommendation: str = Field(
        ..., description="One of: Strong Buy, Buy, Hold, Sell, Strong Sell"
    )

model = OpenAILike(
    id=DEFAULT_LLM_MODEL,
    base_url=DEFAULT_LLM_BASE_URL,
    temperature=DEFAULT_LLM_TEMPERATURE,
    api_key=DEFAULT_LLM_API_KEY,
)
agent_db = SqliteDb(db_file="tmp/agents.db")
finance_agent = Agent(
    name="Finance Agent",
    model=model,
    instructions=instructions,
    tools=[YFinanceTools(all=True)],
    db=agent_db,
    output_schema=StockAnalysis,
    # With output_schema alone, the server forces JSON from token 1 so the model never
    # calls tools and fills the schema with placeholders. parser_model lets the main
    # model call tools freely, then a second LLM pass structures its answer.
    parser_model=model,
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
    print(f"Chat for market financial analysis with {DEFAULT_LLM_MODEL} until entering an empty question")
    print(f"Base URL: {DEFAULT_LLM_BASE_URL}")
    print(f'\n[Tracing: {tracing_status}]\n')
    print('Example of question: why SPCX is low?')
    done = False
    session_id = str(uuid.uuid4())
    agent = finance_agent
    while not done:
        print("Question >:")
        question = input()
        if not question or 'bye' in question:
            done = True
        else:
            # use session id to avoid loading old info from tmp/agents.db
            response = agent.run(question,  session_id=session_id)
            analysis: StockAnalysis = response.content
            print(analysis)
            print("\n\n")