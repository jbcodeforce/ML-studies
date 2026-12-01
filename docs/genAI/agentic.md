---
title: "Agentic AI"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---


???+ info "Update"
    * Updated 12/2026: Fix english. Rework use cases part
    * Created 10/2023

# Agentic AI

An [agent](https://lilianweng.github.io/posts/2023-06-23-agent/) is an orchestrator pattern in which the LLM decides what actions to take based on the current query and context.

## Introduction

The agentic reference architecture was introduced by Lilian Weng and can be summarized in the following figure (lightly adapted):

<figure markdown=span>
![](./diagrams/agent-ref-arch.drawio.png)
</figure>

The **planning** phase includes techniques like Chain of Thought ("think step by step"), Tree of Thoughts (explores multiple reasoning paths), or LLM+P (uses an external long-horizon planner).

**Short-term memory** is the context, limited by the LLM context window size. **Long-term memory** is the vector store supporting maximum inner product search; it is also used to help agents self-improve. **Entity memory** is a third type of memory that keeps information about the subjects of the interactions or the work to be done. Short-term memory also helps exchange data between agents.

Tools are used to call external services or other LLMs. A neuro-symbolic architecture can be built by combining expert system modules with a general-purpose LLM. The LLM routes to the best tool.

In general, an agentic solution implementation may follow the classical scientific method and support iterations over the 7 phases:

<figure markdown=span>
![](./diagrams/7_phases_scientific.drawio.png)
</figure>

Verification is key in this process to capture lessons learned and assess whether the solution is a success.

I believe AI agent applications at scale will be triggered not only by users, but also by systems using asynchronous events. ([Flink](https://jbcodeforce.github.io/flink-studies/)'s capabilities in real-time distributed event processing, state management, and exactly-once consistency with fault tolerance make it well suited as a framework for building such system-triggered agents.)

## Agentic Frameworks

There are some well-established Python libraries to build agents, like [Agno](https://www.agno.com/) (see [dedicated chapter](./agno.md)), AutoGen, LlamaIndex...

At the end of 2025, the OpenAI SDK is supported by many different LLM vendors, so using this lower-level API works fine.

After 2 years of playing with agentic implementations, I prefer a pure Python implementation to avoid black-box libraries like LangChain.

Also, agent result quality depends on the LLM for only 20-30%; the remaining 80% is due to the quality of the [scaffolding](https://youtu.be/Le0DLrn7ta0?t=517). So prefer code to implement the deterministic parts of a problem.

Agentic components and systems (tools, prompts, context, instructions) are as important as the AI model used. Start by using code to solve lower-level problems, and integrate it later as a tool for the model. When using prompts, adopt a consistent, templatized approach.

An efficient software development process is to define project specifications, write tests, write the code with the AI assistant, and validate. Validation can be done using an LLM as a judge, with prompt variations.

```mermaid
flowchart LR
    S[Specs] --> T[Write tests]
    T --> B[Build feature]
    B --> V[Validate]
```

Make tools composable. Use a CLI or text interface. Each tool or MCP server provides a single capability. Each prompt solves one problem. 

Talking about MCP servers, avoid over using them. Local CLIs are preferable.

The approach is to define the goal for the agent, try to code it as a function, and maybe as a CLI. 

Design agentic solutions with production in mind: make sure to have logging, version management, release management, automated deployment, monitoring, and documentation.


### Event-driven AI Agent

[Apache Flink Agent](https://nightlies.apache.org/flink/flink-agents-docs-latest/docs/get-started/overview/) is an open-source framework for building event-driven streaming agents.

There will be multiple patterns supported by Flink.

1. Workflow streaming agents: a directed workflow of modular steps, called actions, connected by events, to orchestrate complex, multi-stage tasks in a transparent and extensible way. This is an implementation of the [SAGA choreography pattern](https://jbcodeforce.github.io/eda-studies/patterns/saga/#services-choreography). [See the Apache Flink Agents git repo](https://github.com/apache/flink-agents.git) and the Python [workflow example](https://github.com/apache/flink-agents/blob/main/python/flink_agents/examples/quickstart/workflow_single_agent_example.py).
1. ReAct: combines reasoning and action, where the user's prompt specifies the goal, then the agent, with tools and an LLM, decides how to achieve it. A [streaming ReAct agent example in Python](https://github.com/apache/flink-agents/blob/main/python/flink_agents/examples/quickstart/react_agent_example.py) demonstrates how to do this with Flink Agents. [See my own implementation with Kafka and OSS Flink](https://github.com/jbcodeforce/flink-studies/tree/main/e2e-demos/agentic-demo).

### Small Specialist Agents

Small Specialist Agents (SSAs) are an agentic approach that performs planning and reasoning to enhance AI capabilities for complex problems using domain-specific knowledge. It may implement the OODA loop (Observe, Orient, Decide, Act), with Hierarchical Task Planning to break bigger tasks into smaller ones. Planning can use up-to-date data to define future actions, so agentic AI can respond swiftly and effectively to changing environments. SSAs can predict maintenance needs, adjust operational parameters to prevent downtime, and ensure that energy production meets demand without excess waste. In healthcare, SSAs may analyze genetic data, medical histories, and real-time responses to various treatments.

[See OpenSSA project](https://github.com/aitomatic/openssa)

## Use cases

* **Article Writing Pipeline**: Agents to plan, write, and review articles. See [research-agent.py](https://github.com/jbcodeforce/ML-studies/blob/main/techno/crew-ai/research-agent.py).
* **Support Representative**: Two agents collaborate with QA to address customer inquiries. Uses memory and web scraping. See [support_crew.py](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai/support_crew.py).
* **Customer Outreach**: Sales lead analysis with Google search tools. See [customer_outreach.py](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai/customer_outreach.py).
* **Job Application**: Multi-agent resume tailoring for job postings. See [job_application.py](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai/job_application.py).
* **Financial Trading**: 4-agent hierarchical system with data analyst, strategist, executor, and risk manager. See [financial_analysis.py](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai/financial_analysis.py).

### LangGraph Examples

* **Adaptive RAG**: Query routing between vector store and web search with document grading and hallucination detection. See [adaptive_rag.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/adaptive_rag.py).
* **ReAct Agent**: Reason and Act pattern with tool calling. See [react_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/react_lg.py).
* **Human-in-the-Loop**: Agent with interrupt for human approval. See [human_in_loop.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/human_in_loop.py).
* **Streaming Chat**: WebSocket streaming with LangGraph. See [main_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/streaming-demo/main_lg.py).

### OpenAI/LangChain Agent Examples

* **Basic Agent**: Agent with retriever and search tools. See [openai_agent.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/openai_agent.py).
* **JSON Agent**: ReAct agent with JSON output parsing. See [json_agent.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/json_agent.py).
* **Agent with Memory**: Conversation history tracking. See [agent_memory.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/agent_memory.py).

### End-to-End Demos

* **Resume Tuning**: Multi-agent pipeline for tailoring resumes to job postings. See [resume_tuning demo](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/resume_tuning).
* **Streaming Demo**: Real-time streaming with human-in-the-loop. See [streaming-demo](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/streaming-demo).
* [My AI Assistant](https://github.com/jbcodeforce/MyAIAssistant): an intelligent personal productivity and knowledge management tool that integrates task management with a semantic knowledge base using LLMs and GraphRAG.
* [km-agent](https://github.com/jbcodeforce/km-agent): multiple Agno agents that build an LLM wiki and perform deep research.
* [Streamhouse ontology with agents]()

## Challenges

The adoption of agents since mid-2023 has highlighted the following challenges:

* Existing demonstrations of agents in action are for very specific use cases and give too much freedom to agents without enough control.
* The cost of running an open-loop agent is high.
* Pure LLM planning, reasoning, and acting is not optimized, and the path to a response may be long. Tasks may be defined more than once.
* Good reasoning results are achieved only with the latest (as of mid-2024) and most expensive LLMs.
* Newly released models show that existing agent workflow implementations can become unstable.
* This is not ready for production use, as responses can hit a dead end in the workflow or loop continuously (until reaching the maximum number of iterations).
* A big prompt for an agent with many tools (Multi-Action Agent) delivers poor results in tool selection.
* Even with larger context windows, there is still the "lost-in-the-middle" problem, where instructions in the middle of the system prompt are ignored by the LLM during generation.
* Even the same LLMs used in the agent lose efficiency over time.

Developers need to address the level of freedom given to the LLMs.

| Type | Decide output | Decide steps to take | Determine step sequences |
| --- | --- | --- | --- |
| Code| Code | Code | Code |
| LLM Call | One step of LLM | Code | Code |
| Chain | Multiple calls to LLM | Code | Code |
| Router | LLM | LLM without cycle | Code |
| State Machine | LLM | LLM with cycle | Code |
| Agent (Autonomous) | LLM | LLM | LLM |

Multiple agents, with more dedicated prompts, smaller lists of tools, even Single Action Agents, and orchestration seem to be a viable approach for agentic solutions. This approach adds complexity in designing, implementing, and tuning the solution, but allows the use of smaller LLMs, local code / MCP servers, and specific prompts. Current research looks at integrating agents with reinforcement learning as tools for trial-and-error learning.


## Guidelines

Agents perform better if we define a role to play, give them a specific prompt to help them focus on a goal, add tools to access external systems, and combine them with other agents to cooperate and chain content between agents.

Focus is becoming more important as context windows become larger. With too much information, the LLM can lose the important points and goals. Think about using multiple agents to split the work and generate better results together.

Too many tools add confusion for agents, as they have a hard time selecting a tool or distinguishing what is a tool, context, or history. Be sure to give them only the tools they need.

For task definition, think about process, actors, and tasks. Have a clear definition for each task, with expectations and context. A task may use tools, should be able to run asynchronously, and can output in different formats like JSON, XML, etc.

## Memory Management

Memory is critical for agents to maintain context, learn from interactions, and improve over time. There are three types of memory:

### Short-Term Memory

Short-term memory holds the current conversation context within the LLM's context window. It includes:

- Current user query and conversation history
- Intermediate results from tool calls
- Agent scratchpad for reasoning steps

```python
# LangGraph message-based state
class State(TypedDict):
    messages: Annotated[list, add_messages]  # Accumulates conversation
```

Implementation with LangGraph checkpointing enables persistence across requests:

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# Thread-based conversation tracking
config = {"configurable": {"thread_id": "user-123"}}
app.invoke({"messages": [HumanMessage(content="Hi")]}, config)
```

See [first_graph_with_tool_and_memory.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/first_graph_with_tool_and_memory.py) for a complete example.

### Long-Term Memory

Long-term memory persists beyond the context window using vector stores. It enables:

- Retrieval of relevant past interactions
- Knowledge base queries
- Learning from historical data

```python
# Store important information in vector store
vectorstore = Chroma.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever()

# Retrieve relevant context during agent execution
relevant_docs = retriever.invoke(user_query)
```

For agent memory implementations, see [agent_memory.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/agent_memory.py).

### Entity Memory

Entity memory tracks information about specific subjects (people, organizations, locations) mentioned in conversations. CrewAI implements this as short-term memory extracted via NLP:

- Person names and attributes
- Organization details
- Location references

This enables agents to maintain a coherent understanding of entities across the conversation without re-extracting information.

## Streaming and Real-Time

For production applications, streaming agent responses improves user experience and enables real-time feedback.

### Token Streaming

Stream tokens as they are generated by the LLM:

```python
async for event in graph.astream_events(
    {"messages": [HumanMessage(content=user_msg)]}, 
    config,
    version="v1"
):
    # Process streaming tokens
    yield event["data"]["chunk"]
```

### WebSocket Integration

For web applications, combine LangGraph with WebSocket for real-time chat:

```python
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    while True:
        message = await websocket.receive_text()
        async for text in get_ai_response(message):
            await websocket.send_text(text)
```

See [main_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos/streaming-demo/main_lg.py) for a complete streaming demo with FastAPI and LangGraph.

### Event-Driven Agents

For system-triggered agents responding to events (not user input), consider:

- Message queue integration (Kafka, RabbitMQ)
- [Apache Flink](https://jbcodeforce.github.io/flink-studies/) for real-time event processing with state management
- Webhook-triggered agent execution

Stream processing frameworks provide exactly-once semantics and fault tolerance for production agent deployments.

## Design Patterns

### The Reflect Pattern

The Reflect pattern implements a self-critique loop where an agent generates output, then critiques its own work to iteratively improve the result. This pattern is effective for writing, code generation, and problem-solving tasks.

```mermaid
flowchart LR
    A[Generate] --> B[Critique]
    B --> C{Good enough?}
    C -->|No| A
    C -->|Yes| D[Output]
```

Implementation involves two prompts:

1. **Generator prompt**: Creates the initial output based on the task
2. **Critic prompt**: Evaluates the output against criteria and suggests improvements
    ```python
    # Simplified reflection loop
    def reflect_loop(task: str, max_iterations: int = 3) -> str:
        output = generator_agent.invoke(task)
        for _ in range(max_iterations):
            critique = critic_agent.invoke({"task": task, "output": output})
            if critique.is_satisfactory:
                break
            output = generator_agent.invoke({"task": task, "previous": output, "feedback": critique})
        return output
    ```

See the [multi_chains.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/multi_chains.py) example, which demonstrates chaining with sequential improvement.

### The Router Pattern

The Router pattern uses an LLM to classify incoming queries and route them to specialized handlers. This reduces prompt complexity and improves response quality.

```mermaid
flowchart TD
    Q[Query] --> R[Router Agent]
    R --> A[Physics Expert]
    R --> B[Math Expert]
    R --> C[Code Expert]
    R --> D[Default Handler]
```

Key implementation aspects:

- Router agent uses structured output to select destination
- Each destination has a focused prompt and potentially different tools
- Fallback to default handler for unmatched queries

See [adaptive_rag.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/adaptive_rag.py) for a LangGraph implementation that routes between vector store and web search.

### Human-in-the-Loop Pattern

This pattern interrupts agent execution to request human approval or input before proceeding with sensitive operations.

```python
# LangGraph implementation with interrupt
app = workflow.compile(
    checkpointer=memory, 
    interrupt_before=["tools"]  # Pause before tool execution
)
```

Use cases:

- Approval before executing destructive operations
- Human verification of retrieved information
- Clarification requests when agent is uncertain

See [human_in_loop.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/human_in_loop.py) and [ask_human_graph.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/ask_human_graph.py) for implementations.

### ReAct Pattern

Reasoning and Acting (ReAct) alternates between thinking steps and action steps, allowing the agent to plan before acting and learn from observations.

The cycle: **Thought** -> **Action** -> **Observation** -> repeat until done.

```python
# ReAct prompt structure
prompt = """
Thought: I need to find information about X
Action: search("X")
Observation: [search results]
Thought: Based on these results, I can conclude...
Action: finish(answer)
"""
```

Implementations:

- [react_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/react_lg.py) - Manual ReAct with LangGraph
- [prebuilt_react_lg.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/langgraph/prebuilt_react_lg.py) - Using LangGraph's prebuilt `create_react_agent`
- [json_agent.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/json_agent.py) - JSON-based ReAct agent

### Multi-Agent Collaboration Pattern

Multiple specialized agents work together, either in sequence or hierarchy, to accomplish complex tasks.

**Sequential Process**: Agents execute in order, passing results to the next agent.

**Hierarchical Process**: A manager agent delegates tasks to worker agents and synthesizes results.

```python
# CrewAI hierarchical example
crew = Crew(
    agents=[analyst, strategist, executor],
    tasks=[analysis_task, strategy_task, execution_task],
    manager_llm=ChatOpenAI(model="gpt-4o"),
    process=Process.hierarchical
)
```

See [financial_analysis.py](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai/financial_analysis.py) for a 4-agent trading system with hierarchical coordination.

### Wiki LLM pattern

For years, the "gold standard" for Large Language Models (LLMs) has been a simple equation: feed them as much high-quality text as possible, specifically the human-curated treasure trove of Wikipedia, and hope they learn the truth.

RAG is essentially a digital librarian: you ask a question, the system searches a database, finds a relevant paragraph, and reads it back to you. It's useful, but it's passive. It doesn't "understand" the connections between documents; it just finds matches.

"Wiki LLM", from Andrej Karpathy, defines the concept of using the LLM as an active librarian. In this pattern, the LLM maintains a structured, evolving "Idea File" or "Knowledge Graph." As it ingests new information, it doesn't just store it, but cross-references it, updates existing entries, and corrects contradictions. This is what researchers call **"Compiled Knowledge"**.

The Wiki pattern is designed for deep research. It allows an AI agent to build a synthetic brain that grows more intelligent and interconnected the more data it ingests.

[See demonstration with Agno agent](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno/llm-wiki) and [km-agent](https://github.com/jbcodeforce/km-agent).

## Technologies

### Agent maturity model

* **Assisted**: leveraging a single agent session as a peer; every edit gets reviewed.
* **Parallel**: the engineer runs multiple sessions in parallel and plays the role of orchestrator. The limit is the human's ability to decide on next steps and review the work done.
* **Supervised autonomy**: the agent is the orchestrator of multiple sub-agents. The human instructs these orchestrators on how they need to behave.
* **AI-native**: 1000+ agents running in parallel every day, driven by intent and triggered by human activities.

### Claude Code

[Anthropic's agentic coding tool](https://code.claude.com/docs/en/overview) is a specific, very efficient, agentic solution for software development. It runs in the terminal.

#### How to write good CLAUDE.md or AGENTS.md

* Be concise.

### Cursor and AI IDEs

[Cursor AI](https://cursor.com/features) is an amazing IDE with agent capabilities to develop software. I use it on a daily basis.

To set up Cursor to use a local LLM:

* Extend the context window of the downloaded model by creating a Modelfile
    ```
    FROM gemma4:26b
    PARAMETER num_ctx 65536
    # other values: 262544,  131272, 32768
    ```
* `ollama create gemma4-coding:latest -f Modelfile`
* Start Ollama or oMLX.
* Go to grok.com to get an auth token and a URL.
* Go to Cursor > Settings > Cursor Settings > Models, and scroll down to find a link to create a custom model.
* Enter the model name `qwen36-agent:latest`, and in the API Key section, select the OpenAI API, set a random key, and specify the Ollama URL: `http://address-of-grock/v1`

???- question "How to use a Claude skill with Cursor?"
    Agent skills require a SKILL.md file (which contains metadata and instructions) and live in a dedicated skills folder. To make a Claude skill available in your Cursor environment, place or symlink the skill directory into your repository's `.cursor/skills/` folder.
    
    ```sh
    # Copy a Claude Code skill to your local Cursor workspace
    cp -r ~/.claude/skills/your-skill-name .cursor/skills/
    # OR create a symlink for automatic syncing
    ln -s ~/.claude/skills/your-skill-name .cursor/skills/your-skill-name
    ```

    Once in Cursor, you can manually invoke the skill in your chat panel by typing a forward slash (`/`). When the command palette pops up, you will see your available skills and commands to trigger them.

### [IBM's Bob IDE](https://www.ibm.com/products/bob)

[See separate chapter.](./ibm_bob.md)

### [Agno](https://www.agno.com/)

Agno seems to be one of the best SDKs for developing agents. [See my code with oMLX as a local server](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno) and [the dedicated chapter](./agno.md).

### [Pi.dev](https://pi.dev/)

Pi is a minimalist terminal AI agent harness that exposes what it is doing so users can improve prompts and tool executions. By default, it provides an agent with four simple tools (read, write, edit, and bash), allowing you to layer on extensions, skills, and model controls to fit your exact workflow.

You can configure the Pi Coding Agent to use a local LLM with an OpenAI-compatible API by defining the local endpoint in your `~/.pi/agent/models.json` configuration.

```yaml
  "providers": {
    "m3_omlx": {
      "baseUrl": "http://localhost:7999/v1",
      "api": "openai-completions",
      "apiKey": "local-key",
      "models": [
        {
          "id": "Ornith-1.5-9B-6bit",
          "input": [
            "text",
            "image"
          ]
        }
      ]
    },
```

???+ question "How to use a specific provider?"
        ```sh
        pi --provider m3_omlx --model Ornith-1.5-9B-6bit
        pi --provider m5_omlx --model Qwen3.8-27B-4bit
        ```


* Pi relies heavily on structured context files to prevent prompt drift and save tokens. Pi walks up directory paths and concatenates all AGENTS.md files found at startup:
    * `~/.pi/agent/AGENTS.md`: global preferences
    * `./AGENTS.md`: project-specific rules
* Place a SYSTEM.md file (system prompt tuning) in your directory to append to or replace Pi's base prompt when you need specialized persona framing.
* Skills can be added under `.pi/skills`. As an example, an agno-agent-builder skill has been added. Start the Pi harness with the path of the skill:

```sh
# In Pi settings or TUI
pi --skill .pi/skills/agno-agent-builder
# Non-interactive single-turn stdout output ideal for piping into Unix chains
pi -p "query"
# Emits structured streaming JSON events for external tool consumers
pi -p "query" --mode json
```

Then, within a session:

```sh
/skill:agno-agent-builder 
```

* Pi treats session history as a branching tree rather than a linear stack. Use `/tree` to visualize conversational decision branches. Branch off experiments using `/fork` or `/clone` without polluting or losing context from alternative solutions.
* Pi automatically compacts older context.
* Extensions are installed with `pi install npm: `. A common extension is `pi-web-access`, which adds live web searching and scraping capabilities.

| Shortcut / Command | Action|
| ---- | ---- |
| @filename | Fuzzy-find local files to attach directly to the prompt.|
| ! command | Execute a shell command directly in-line and send stdout to the agent. |
| !! command | Execute a shell command locally without feeding the output to the model context. |
| Ctrl + L / /model | Open the interactive model picker to switch providers mid-session. |
| Ctrl + P | Instantly cycle through your scoped default models. |
| Shift + Tab | Cycle reasoning/thinking budgets (off, low, medium, high, max). |
| pi -c / pi -r |Instantly continue the latest session (-c) or browse history (-r).|

### oMLX server

[oMLX](https://github.com/jundot/omlx) optimizes local inference on Apple Silicon Macs. oMLX leverages native macOS architectures, continuous batching, and a two-tier KV cache (RAM/SSD) to drastically reduce time-to-first-token. Use the hot cache to speed up other agent requests. It is under continuous, heavy development, with new model support and performance improvements.

For performance measurement, it is important to consider both phases:

* Prefill takes time (94% of the time).
* Decode phase.

Also, a dense model reads the whole network, while an MoE model activates fewer parameters. In future AI systems, we will need to run multiple small models.

**Some tips:**

* Keep 4-5 GB of memory for macOS. A 9 GB model works well; a 27 GB model often runs out of memory (OOM).
* Use `omlx-cli launch pi --model ... --api-key ...`.
* Run oMLX off a high-speed external NVMe enclosure over Thunderbolt 4/5 if you run heavy multi-turn sessions daily.
* Use 4-bit or 8-bit MLX models from Hugging Face (mlx-community).
* oMLX dynamically unloads inactive layers when switching tasks.
* For running dense, high-parameter models, oMLX supports pipeline parallelism over Thunderbolt links between two or more Macs. The Mac running the active coordinator dashboard acts as rank zero and holds the later transformer layers, while peer Macs load the earlier layers and keep their portions of the KV cache locally. Splitting a model (like a 27B-parameter LLM) across two networked machines via a direct cable increases usable generation speed compared to running it constrained on a single machine. [See this note](https://github.com/jundot/omlx/blob/main/docs/distributed-cluster.md).
* Use oMLX with a lightweight tunnel (like Pinggy or Cloudflare Tunnels) to access your local Mac's GPU from a mobile device or remote laptop. [See this article](https://medium.com/@bishakhghosh0/omlx-a-high-performance-local-llm-server-for-apple-silicon-with-global-access-via-pinggy-2151f3e8821d).

???- info "Setting up a private Thunderbolt bridge"
    * Go to System > Network and specify a manual IP address on both Macs, like 169.254.100.71 and 169.254.100.70.
    * In each oMLX, go to Settings > Advanced > Enable Distributed, restart both oMLX instances, and accept discovering devices on the network.
    * A cluster tab should now be present. The Mac on the private network should be visible.
    * Pair the main host to the remote Mac. On the second Mac, click "Show code instead". It fails with: "The previous join is cancelled on this Mac, but the other Mac has not confirmed cleanup yet. Retry when it is reachable."

### [LangChain Agent module](https://python.langchain.com/v0.1/docs/modules/agents/)

The SDK was interesting in 2024, but it was too abstract, with unnecessary constructs.
In agents, a language model is used as a reasoning engine to determine which actions to take and in which order.

In 2026, I am removing LangChain content from this repo.

[LangChain agents package API doc.](https://api.python.langchain.com/en/latest/_modules/langchain_core/agents.html)

#### LangGraph

[LangGraph](../coding/langgraph.md) is a library for building stateful, multi-actor applications with cycles. It supports the Router, State Machine, and Chain patterns effectively.

Key features for agents:

- **StateGraph**: Define nodes (agents) and edges (transitions) with conditional routing
- **Checkpointing**: Persist state for human-in-the-loop and recovery
- **Streaming**: Real-time token and event streaming
- **Prebuilt agents**: `create_react_agent` for quick ReAct implementations

```python
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(State)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")
app = workflow.compile(checkpointer=MemorySaver())
```

### OpenAI SDK

The OpenAI SDK has become a de facto standard for tool calling, supported by multiple LLM vendors (Anthropic, Mistral, Groq, etc.). Using this lower-level API provides more control and avoids framework lock-in.

```python
from openai import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What's the weather?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
        }
    }]
)
```

For agent implementations using OpenAI, see:

- [openai_agent.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/openai_agent.py) - Agent with retriever and search tools
- [agent_memory.py](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai/agent_memory.py) - Agent with conversation memory

### Pydantic AI

[Pydantic AI](../techno/pydantic.ai.md) is an agent framework by the Pydantic team, bringing a FastAPI-like developer experience to GenAI applications.

Key features:

- Model-agnostic: supports OpenAI, Anthropic, Gemini, Ollama, Mistral, and more
- Type-safe with Pydantic models for structured input/output
- Native streaming support
- Dependency injection for tools

### Model Context Protocol (MCP)

[MCP](./mcp.md) is a protocol by Anthropic that standardizes how AI assistants call external tools and services. It enables:

- Standardized tool definitions across LLM providers
- Remote MCP servers for tool hosting
- Integration with IDEs like Cursor

MCP is becoming important for building portable agent tools that work across different LLM platforms.

### CrewAI

[crewAI](https://www.crewai.com/) is a framework to develop applications using multiple agents. It uses the concepts of Agent, Task, and Crew to organize the work between agents. These concepts are common to any agentic AI solution.

```python
from crewai import Agent, Task, Crew
```

An agent needs the following 6 elements:

1. Role playing: agents perform better when role playing. It is mapped to the first statement in a prompt, and it is a common practice in prompt engineering.

    ```python
    writer = Agent(
                role="Content Writer",
                goal="Write insightful and factually accurate "
    ```

1. Focus on goals and expectations to better prompt the agent: "give me an analysis of xxxx stock". Too much content in the context window confuses the model and may cause hallucinations. Splitting the work across multiple agents may be a better solution than using a single prompt.
1. Tools are used to call external systems and are well described, so the model can build parameters for the function and assess when to call it. Too many tools also add to the confusion, and small models have a hard time selecting tools. So consider having multiple agents, each with only the tools they need to do their task.
1. Cooperation has proved to deliver better results than a single big model. Models can take feedback from each other and delegate tasks.
1. Guardrails help prevent models from looping over tool usage and hallucinating, and help deliver consistent results. Models work on fuzzy input and generate fuzzy output, so it is important to set guardrails to control outcomes or runtime execution.
1. Memory is important to keep better context, understand what was done so far, and apply this knowledge to future execution. Short-term memory is used during the crew's execution of a task. It is shared between agents even before task completion. Long-term memory is used after task execution and can be used in any future task. LTM is stored in a DB. Agents can learn from previous executions, which should lead them to self-improve. The last type of memory is entity memory (person, organization, location). It is also short-term and keeps information about the entities extracted by NLP.

CrewAI has tools to scrape websites, search the internet ([Serper](https://serper.dev/)), load customer data, tap into previous conversations, load data from a CRM, check existing bug reports, check existing feature requests, check ongoing tickets, etc.

See code examples in [the techno/crew-ai folder](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai).

#### Some guidelines

* Adapt the task and agent granularity.
* Tasks can be executed in different ways (parallel, sequential, etc.), so test and iterate.
* With the agent delegation parameter, an agent can delegate its work to another agent that is better suited to a particular task.
* Try to add a QA agent to control and review task results.
* Tools can be defined at the agent level, so they apply to any task, or at the task level, so the tool applies only to that task. A task tool overrides agent tools.
* Tools need to be versatile, fault tolerant, and implement caching. Versatile means the fuzzy input is well interpreted by the model, the relevant tools are called, and structured input parameters are extracted in the form of JSON or key-value pairs.
* To be fault tolerant, a function can stop execution, retry with exponential backoff, or report an error message to the LLM so it can better extract and format parameters.
* CrewAI offers a cross-agent caching mechanism. It is also compatible with LangChain tools.
* Think like a manager: define the goal and the process to follow. Which people do I need to hire to get the job done? Use keywords and specific attributes for the role the agent needs to play.

### AutoGen

[Microsoft AutoGen](https://microsoft.github.io/autogen/) is a multi-agent conversation framework that helps developers build LLM workflows. The first abstraction is a ConversableAgent.

### OpenSSA

[Small Specialist Agents for Problem-Solving](https://github.com/aitomatic/openssa)

## Framework Comparison

| Framework | Best For | Multi-Agent | Streaming | Learning Curve |
|-----------|----------|-------------|-----------|----------------|
| Agno      | Stateful, Team, Workflow, Agent, integration, MCP | Yes | Yes | Low. By far the best |
| Paperclip | | | | |
| LangGraph | Stateful workflows, cycles | Yes (subgraphs) | Yes | Medium |
| CrewAI | Role-based collaboration | Yes (crews) | Limited | Low |
| Pydantic AI | Type-safe agents | No | Yes | Low |
| OpenAI SDK | Direct LLM control | Manual | Yes | Low |
| AutoGen | Conversational agents | Yes | Yes | Medium |

## Code Examples Summary

| Category | Examples |
|----------|----------|
| **Agno** | [Agentic/agno folder](https://github.com/jbcodeforce/ML-studies/tree/main/code/agents/agno) |
| **LangGraph** | [langgraph folder](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/langgraph) |
| **CrewAI** | [crew-ai folder](https://github.com/jbcodeforce/ML-studies/tree/main/techno/crew-ai) |
| **OpenAI Agents** | [openai folder](https://github.com/jbcodeforce/ML-studies/tree/main/code/LLM/langchain/openai) |
| **E2E Demos** | [e2e-demos folder](https://github.com/jbcodeforce/ML-studies/tree/main/e2e-demos) |

## References

* [LLM Powered Autonomous Agents - Lilian Weng](https://lilianweng.github.io/posts/2023-06-23-agent/)
* [Prompt engineering with external APIs](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/#external-apis)
* [Agno Agents documentation](https://docs.agno.com/agents/overview)
* [Crew-ai tutorial on deeplearning.ai](https://learn.deeplearning.ai/courses/multi-ai-agent-systems-with-crewai)
* [AI Agents in LangGraph - deeplearning.ai](https://learn.deeplearning.ai/courses/ai-agents-in-langgraph)
* [ReAct pattern implementation](https://til.simonwillison.net/llms/python-react-pattern)
* [LangGraph product documentation](https://langchain-ai.github.io/langgraph/)
* [Pydantic AI documentation](https://ai.pydantic.dev/)
* [Model Context Protocol specification](https://modelcontextprotocol.io/)
