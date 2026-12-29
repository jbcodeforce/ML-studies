# Agents & LLM

Agents, large language models, and retrieval-augmented demos built on local or remote model servers. This context owns the agent, tool, retrieval and embedding vocabulary used by the Agno, LangChain, LangGraph and end-to-end demos.

## Language

**LLM**:
A large language model, served locally or remotely, that generates text in response to a **Prompt**.
_Avoid_: chat model

**Agent**:
A program that uses an **LLM** to decide its next step and may act through **Tools** or search a **Knowledge base**.
_Avoid_: bot, assistant

**Team**:
A group of **Agents** coordinated to work together on a shared task, such as research and reporting.
_Avoid_: crew, squad

**Workflow**:
A predefined sequence of steps, possibly involving **Agents** and **Tools**, that a run follows in order.
_Avoid_: chain

**Graph**:
A state machine of nodes and conditional edges, used to model multi-step behaviour with explicit state.
_Avoid_: flowchart

**Tool**:
A callable capability an **Agent** can invoke, such as a search or a data lookup, whose result returns to the **Agent** as an observation.
_Avoid_: capability, function call

**Prompt**:
The input given to an **LLM**, including the user's request and any context supplied for that run.
_Avoid_: input text

**System prompt**:
The standing instruction that sets an **Agent**'s role and rules for every run.
_Avoid_: instructions

**Memory**:
What an **Agent** retains across turns of a **Session**, such as conversation history and past findings.
_Avoid_: history

**RAG**:
Retrieval-Augmented Generation, answering a question from **Chunks** retrieved from a **Knowledge base** before the **LLM** generates the reply.
_Avoid_: retrieval pipeline

**Embedding**:
A numeric vector representation of text, produced by an embedding model, used to find text that is similar in meaning.
_Avoid_: vector representation

**Vector store**:
The storage and index that holds **Embeddings** and retrieves **Chunks** by similarity to a query **Embedding**.
_Avoid_: database

**Document**:
A source text, such as a file or web page, that is split into **Chunks** for a **Knowledge base**.
_Avoid_: file, page

**Session**:
One conversation run with an **Agent**, within which **Memory** is retained.
_Avoid_: chat, conversation

**Knowledge base**:
A searchable collection of **Documents**, stored as **Chunks** with **Embeddings** in a **Vector store**, that an **Agent** can consult.
_Avoid_: corpus

**Chunk**:
A passage split from a **Document** so it can be embedded, stored and retrieved on its own.
_Avoid_: fragment, snippet

**LLM server**:
A service that hosts an **LLM** or an embedding model and answers requests over a network interface.
_Avoid_: backend, API server

**AgentOS**:
A runtime that exposes one or more **Agents** as a servable application.
_Avoid_: agent server

**Human-in-the-loop**:
A pause in a run where a person must approve, correct or supply input before the **Agent** or **Workflow** continues.
_Avoid_: human oversight

**ReAct**:
A loop in which the **LLM** reasons, calls a **Tool**, observes the result, and repeats until it can answer.
_Avoid_: chain-of-thought loop

## Relationships

- An **Agent** is served by an **LLM server** and may be combined into a **Team**, sequenced in a **Workflow**, or modelled as a **Graph**.
- **RAG** connects an **Agent** to a **Document**:
A source text, such as a file or web page, that is split into **Chunks** for a **Knowledge base**.
_Avoid_: file, page

**Session**:
One conversation run with an **Agent**, within which **Memory** is retained.
_Avoid_: chat, conversation

**Knowledge base**: a query is embedded, similar **Chunks** are retrieved from the **Vector store**, then passed to the **LLM**.
- **Memory** belongs to a run or **Session**, while a **Knowledge base** persists across runs.

## Flagged ambiguities

- **Agent** vs **assistant** / **bot**: resolved to **Agent** for anything that acts through **Tools**; a plain chat interface without tools is not an **Agent**.
- **Workflow** vs **Graph**: **Workflow** is an ordered sequence of steps; **Graph** is a state machine with branches and shared state.
- **Knowledge base** vs **Vector store**: the **Knowledge base** is the searchable collection an **Agent** consults; the **Vector store** is the embedding index underneath it.
