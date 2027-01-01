# Agents

Agentic AI with Agno and old studies in LangGraph, as I do not like LG I will remove code once moved to agno.

Agno agent experiments with local LLMs (oMLX). The [agno chapter summarizes](https://jbcodeforce.github.io/ML-studies/genAI/agno/) the different code approaches. The [Agno repository is the exhaustive source](https://github.com/agno-agi/agno.git). There is also a [git repo with agent skills to develop agent based solutions: agent-platform](https://github.com/agno-agi/agentos-render).

As Agno is in heavy development, upgrade to the [latest agno SDK](https://www.agno.com/products/sdk). The folder structure tries to reflect the agno/cookbook folder.

See  also the [agentic chapter](https://jbcodeforce.github.io/ML-studies/genAI/agentic).

## Environment

```sh
cd python && uv sync --extra agents
# in python
source .venv/bin/activate
```

### LLM server (oMLX) and configuration

There are two ways to access an oMLX server: 1/ remote on another machine on the LAN or over a thunderbolt connection (169.254.130.185 (M5) or 183 (M3)), 2/ local. The proposed setting is to use both, for example the embedder on the local machine as it needs less memory.

For local, start an oMLX server with [start_omlx.sh](./start_omlx.sh). Verify with:

```bash
curl -s http://127.0.0.1:7999/v1/models -H "Authorization: Bearer local-key" | jq .
# M5 
curl -s http://10.0.0.149:7999/v1/models -H "Authorization: Bearer local-key" | jq .
# M3
curl -s http://10.0.0.148:7999/v1/models -H "Authorization: Bearer local-key" | jq .
```

Set environment variables in an `.env` file, and reference this file with `ML_ENV_FILE`:

```sh
# Under project folder
export ML_ENV_FILE=$PWD/.env
```

The `.env` has the following variables:

```sh
LLM_BASE_URL=
LLM_MODEL=
LLM_TEMPERATURE=0.4
LLM_API_KEY=local-key
EMBEDDER_MODEL=bge-small-en-v1.5-8bit
EMBEDDER_BASE_URL=http://10.0.0.148:7999/v1
```

[`agno_sdk/config.py`](./agno_sdk/config.py) prepares these variables and is reused by all the demos.

## Expose an agent with AgentOS

The finance agent can be exposed with AgentOS:

```sh
uv run -m agno_sdk.quickstart.first_agent_os
```

[`config.yaml`](./agno_sdk/quickstart/config.yaml) defines the quick prompts. If the agent_os runs on http://localhost:7777, use [os.agno.com](https://os.agno.com) to add a new connection to the local agent, then use chat to interact with the agent.

Some troubleshooting:

* Open a new browser tab and navigate directly to http://localhost:7777/config. If this fails to load, your AgentOS process is either not running or bound to a different port.
* Modern browsers block public HTTPS websites like os.agno.com from making requests to localhost by default. Your enterprise may also block such configuration.

## Lessons learned

* **Structured output with tools:** with `output_schema` alone, an MLX/oMLX server forces JSON from the first token, so the model never calls its tools and fills the schema with placeholders (`0.0`, `N/A`). Add `parser_model=model` so the main model calls tools freely and a second pass structures the answer. See [`first_mlx_agent_with_tool.py`](./agno_sdk/quickstart/first_mlx_agent_with_tool.py).
* **Tracing:** `setup_tracing` needs `openinference-instrumentation-agno` (already in `pyproject.toml`). Traces and spans are stored in the agent's SqliteDb.
* **Sessions:** pass a `session_id` to `agent.run(...)`, otherwise old runs stored in the database are fed back as history.
* **Database path:** `SqliteDb(db_file="tmp/agents.db")` is relative to the working directory, so running from `agents/` and from `agents/agno_sdk/` creates two different files.
* **Inspect the database:** `uv run python -m agno_sdk.view_agent_db <db_file> [all|tables|sessions|traces|trace <id>] [-n N]`.

## Navigate to Agno source and API inside VScode or Cursor

To jump to agno source with **F12** (or Cmd+Click):

1. **Interpreter**: the venv with `agno` is at `code/.venv`. The project sets this via `.vscode/settings.json` and `pyrightconfig.json` (venvPath + venv). If you still get "no definition found":
   - Open Command Palette → **Python: Select Interpreter**.
   - Pick the one under **ML-studies/code/.venv** (path ending in `ML-studies/code/.venv`).
2. **Sync**: run `uv sync` from `ML-studies/code` so `agno` is installed in that venv.
3. **Reload**: reload the window (Command Palette → **Developer: Reload Window**) after changing the interpreter or config.
4. **Multi-root**: if the workspace has several roots (e.g. MyAIAssistant + ML-studies), ensure the interpreter you select is the one from **ML-studies/code/.venv**, not another project's venv.

In **Cursor**: add `https://docs.agno.com/llms-full.txt` under Preferences → Cursor Settings → Indexing & Docs so the AI can use the Agno API when coding.

## List of studies and agents in `agno_sdk/`

**12/30/2026**

* **Financial stock analyst:**  uv run python -m agno_sdk.quickstart.first_mlx_agent_with_tool
    ```sh
    what are the recommendations for SPCX?

    ticker='SPCX' company_name='Space Exploration Technologies Corp. (SpaceX)' current_price=132.01 market_cap='~$1.79T' pe_ratio=48.0 week_52_high=225.64 week_52_low=104.83 summary='High-growth aerospace/connectivity/AI franchise trading well below its 52-week high with a very rich valuation.' key_drivers=['Starlink/connectivity and launch services growth — revenue growth ~161%, gross margin ~56.8%, EBITDA margin ~36.6%', 'Falcon 9/Heavy/Starship launch cadence and government/commercial payload demand', 'AI segment (Grok, X, compute) — new revenue stream, though unproven at scale'] key_risks=['Valuation: ~48x forward / ~574x trailing P/E with EPS of only $0.23; price is ~41% below the 52-week high and below both the 50-day ($144.78) and 200-day ($143.86) averages — momentum is negative', 'Execution risk on Starship and AI segment; high capital intensity and concentration in Elon Musk-led operations', "Analyst skew: 8 Strong Buy / 25 Buy / 6 Hold / 2 Sell / 0 Strong Sell (38 opinions) — consensus 'Buy,' but 2 sells and 6 holds signal caution"] recommendation='Hold'
    ```

    Example questions for the finance agent: `what is the current analysis for NVDIA?`, `Compare NVDA and AMD — which looks stronger?`, `What's Tesla's P/E ratio and how does it compare to the industry?`

* **Hackernews agent:** 
    ```sh
    uv run python -m agno_sdk.demos.hackernews_agent
    ```
* **active research**: a REPL to study a pasted text with a researching agent
    ```sh
    uv run python -m agno_sdk.demos.active_research
    ```

* **Get agents.db database content:** 
    ```sh
    uv run python -m agno_sdk.view_agent_db agno_sdk/tmp/agents.db traces
    ```
* Run an agent dedicated to **search for a specific** subject like Apache Flink (streams the response)
    ```sh
    uv run python -m agno_sdk.demos.flink_news_search
    ```

### Top-level scripts

| Source | Intent | Command |
|--------|--------|---------|
| [`quickstart/first_mlx_agent_with_tool.py`](./agno_sdk/quickstart/first_mlx_agent_with_tool.py) | Finance agent backed by an oMLX LLM via an OpenAI-compatible server. Demonstrates instructions, tools (YFinance), SQLite session storage, structured output (`BaseModel` + `parser_model`), datetime context, and tracing. | `uv run python -m agno_sdk.quickstart.first_mlx_agent_with_tool` |
| [`quickstart/first_agent_os.py`](./agno_sdk/quickstart/first_agent_os.py) | Exposes the finance agent through Agno AgentOS (FastAPI) so it can be used from [os.agno.com](https://os.agno.com/). | `uv run python -m agno_sdk.quickstart.first_agent_os`|
| [`demos/hackernews_agent.py`](./agno_sdk/demos/hackernews_agent.py) | Hacker News report agent, same structure as the finance agent (db, session, tracing). | `uv run python -m agno_sdk.demos.hackernews_agent` |
| [`demos/flink_news_search.py`](./agno_sdk/demos/flink_news_search.py) | Apache Flink news search agent with web search tools and streamed response. | `uv run python -m agno_sdk.demos.flink_news_search` |
| [`demos/workspace_agent.py`](./agno_sdk/demos/workspace_agent.py) | Workspace tools to read/write/edit/search/shell in a local directory set by `WORKSPACE_DIR`. |  `uv run python -m agno_sdk.demos.workspace_agent` |
| [`demos/self_learning_finance_agent_with_tool.py`](./agno_sdk/demos/self_learning_finance_agent_with_tool.py) | Self-learning agent: saves insights to a knowledge base with human-in-the-loop confirmation before persisting learnings. |  `uv run python -m agno_sdk.demos.self_learning_finance_agent_with_tool` |
| [`adaptive_rag.py`](./agno_sdk/adaptive_rag.py) | router (vectorstore vs web search), per-document relevance grading, query rewrite + re-retrieval, and hallucination/answer grading with bounded retries. Retrieval via `Knowledge` over Chroma (`agent_domain_store/`), web search via `DuckDuckGoTools`. Unit tests in [`tests/test_adaptive_rag.py`](./agno_sdk/tests/test_adaptive_rag.py). | `uv run python -m agno_sdk.adaptive_rag --question "how does agent memory work?"` |

| [`knowledge/omlx_adv_rag.py`](./agno_sdk/knowledge/omlx_adv_rag.py) | Agentic RAG over a Qdrant vector store (oMLX embedder, hybrid search, metadata filters), streamed answer. Implements the [agent search over knowledge](https://github.com/agno-agi/agno/blob/main/cookbook/00_quickstart/agent_search_over_knowledge.py) cookbook pattern. [`prepare_vs.py`](./agno_sdk/knowledge/prepare_vs.py) loads the documents from a manifest. See [`knowledge/README.md`](./agno_sdk/knowledge/README.md). |  |
| [`omlx_paper_deep_researcher.py`](./agno_sdk/omlx_paper_deep_researcher.py) | Single-file deep researcher: reads a research paper, summarizes it, and proposes a learning path, on a local oMLX server (`:7999`). |  |
| [`omlx_code_agent.py`](./agno_sdk/omlx_code_agent.py) | Simple Claude Code-style agent (files, git) on oMLX or `mlx_lm.server`. |  |
| [`olmx_learning.py`](./agno_sdk/olmx_learning.py) | LearningMachine demo: oMLX/Codestral for chat, Ollama for background extraction of user profile and memories. Documents the split when local models lack reliable tool calling. |  |
| [`qa_agent.py`](./agno_sdk/qa_agent.py) | Software quality-assurance agent: code analysis and test-run tools, SQLite memory and optional knowledge base. Unit tests are in [`tests/`](./agno_sdk/tests/). | |
| [`view_agent_db.py`](./agno_sdk/view_agent_db.py) | Reusable CLI to inspect the sessions, runs, traces and spans stored in any agent SqliteDb file. | |
| [`templates/base_agno.py`](./agno_sdk/templates/base_agno.py) | Starting template for a new agent. | |

### [`deep_researcher/`](./agno_sdk/deep_researcher/)

Step-by-step build of a multi-agent investment research system based on [Agno deep research](https://docs.agno.com/use-cases/deep-research/overview). Modular layout with dedicated agent definitions and tests. See [`README.md`](./agno_sdk/deep_researcher/README.md).

| Source | Intent |
|--------|--------|
| [`deep_research_agents.py`](./agno_sdk/deep_researcher/deep_research_agents.py) | Agent definitions: market analyst (DuckDuckGo + YFinance), financial analyst, technical analyst, risk officer, memo writer, committee chair. |
| [`main.py`](./agno_sdk/deep_researcher/main.py) | Workflow entry point: wires agents into a `Parallel` + `Step` pipeline for investment memo generation. |
| [`tests/`](./agno_sdk/deep_researcher/tests/) | Integration tests for YFinance, DuckDuckGo, agent wiring, and workflow execution. |

### [`llm-wiki/`](./agno_sdk/llm-wiki/)

Karpathy-style personal wiki: immutable sources, curated markdown pages, SqliteDb sessions, and Chroma embeddings. See [`llm-wiki/README.md`](./agno_sdk/llm-wiki/README.md).

| Source | Intent |
|--------|--------|
| [`wiki_cli.py`](./agno_sdk/llm-wiki/wiki_cli.py) | CLI entry point: `chat`, `ask`, `ingest`, `reindex`, `index-folder`. |
| [`llm_wiki/agent.py`](./agno_sdk/llm-wiki/llm_wiki/agent.py) | Wiki agent factory with knowledge retrieval over `wiki/` and indexed corpus. |
| [`llm_wiki/indexing.py`](./agno_sdk/llm-wiki/llm_wiki/indexing.py) | Embed and index markdown into Chroma. |
| [`llm_wiki/tools.py`](./agno_sdk/llm-wiki/llm_wiki/tools.py) | Agent tools for reading and writing wiki pages. |
| [`wiki/`](./agno_sdk/llm-wiki/wiki/) | Curated markdown knowledge base (pages, `index.md`, `log.md`). |

### [`workflows/`](./agno_sdk/workflows/)

Agno workflow examples running locally. See [`workflows/README.md`](./agno_sdk/workflows/README.md).

| Source | Intent |
|--------|--------|
| [`daily_ai_news_search_summary.py`](./agno_sdk/workflows/daily_ai_news_search_summary.py) | Four-step workflow: prepare search input, research team (HackerNews + web search), prepare writer input, summary writer. Demonstrates `Step` events, session/run IDs, team composition, and SQLite workflow persistence. |

## Use user preferences

* [Work with the Memory manager](https://docs.agno.com/memory/working-with-memories/overview) to keep user preferences, with instructions that should include:
    ```markdown
    ## Memory

    You have memory of user preferences (automatically provided in context). Use this to:
    - Tailor recommendations to their interests
    - Consider their risk tolerance
    - Reference their investment goals
    ```
    And add this to the agent:
    ```python
        db=agent_db,
        memory_manager=memory_manager,
        enable_agentic_memory=True,
        add_datetime_to_context=True,
        add_history_to_context=True,
        num_history_runs=3,
    ```

* Use `add_history_to_context=True` to keep multi-turn conversations. [See the history doc.](https://docs.agno.com/database/chat-history)
    ```python
    # Get user-assistant message pairs
    chat_history = agent.get_chat_history(session_id="chat_123")

    # Get all messages from the session
    messages = agent.get_session_messages(session_id="chat_123")

    # Get the last run output with metrics
    last_run = agent.get_last_run_output()
    ```

* Human in the loop before executing a tool: [example](https://github.com/agno-agi/agno/blob/main/cookbook/00_quickstart/human_in_the_loop.py)
    ```python
    @tool(requires_confirmation=True)
    def save_learning(title: str, learning: str) -> str:
        ...

    Agent(
        ...
        tools=[save_learning],
        knowledge=learnings_kb,
        search_knowledge=True,
    )
    ```

## Agno cookbook relevant examples

* [Agentic Search over Knowledge](https://github.com/agno-agi/agno/blob/main/cookbook/00_quickstart/agent_search_over_knowledge.py), implemented in [knowledge](./agno_sdk/knowledge).
* [State management](https://github.com/agno-agi/agno/blob/main/cookbook/00_quickstart/agent_with_state_management.py)
* [Typed input-output](https://github.com/agno-agi/agno/blob/main/cookbook/00_quickstart/agent_with_typed_input_output.py)