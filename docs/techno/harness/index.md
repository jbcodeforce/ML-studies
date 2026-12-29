---
title: "Harnesses"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---
# Harnesses

## Claude Code

???- info "Updates"
    03/17/2026

An agentic coding assistant which not only addresses coding, but also discovery and design.

The architecture of the assistant looks like:

![](./images/arch.drawio.png)

* **CLAUDE.md** file represents memory across sessions. It can include style guidelines and common commands. This file is automatically loaded into the context.
* [See overview](https://code.claude.com/docs/en/overview) for installation and getting started.
*  Claude Code offers a variety of settings to configure [See the settings article.](https://code.claude.com/docs/en/settings) See also ~/.claude/settings.json


### Capabilities

* Conversation history is stored locally, which is loaded into context.
* Can launch sub-agents
* Manage to dos
* Refer back to previous information
* Agentic search
* A marketplace is a collection of plugins that can be installed into Claude Code. Plugins extend Claude Code's capabilities with company-specific knowledge, tools, and workflows. 
* [Plugins](https://code.claude.com/docs/en/plugins) can contain skills, hooks, agents and commands.

### Integrating with existing git repo.

Here are 3-step playbook for getting Claude Code productive and safe on existing repos.

* Create a first CLAUDE.md file. Don't use /init as-is — it produces bloated output. As good practices:

| Include | Exclude |
| --- | --- |
| Shell commands LLM can't guess | Anything LLM can figure out from code |
| Code style rules that differ from defaults | Standard language conventions |
| Testing instructions and preferred runners | Detailed API docs (links to existing content instead) |
| Architectural decisions specific to your project | Long explanations or tutorials
| Common gotchas or non-obvious behaviors | File-by-file codebase descriptions |

* Adopt TDD
* Plan First, then Scale with skills and plugins.
    * Planning is most valuable when you're uncertain about the approach or the change spans multiple files. Ctrl-G to update the plan.
    * Prefer CLIs over MCP
    * Leverage plugin like [Superpowers](https://claude.com/plugins/superpowers)
    * Manage context aggressively — Use /clear between unrelated tasks, /compact to summarize mid-session, and subagents for investigation

### Useful prompts

| Goal | Prompt |
| --- | ---| 
| Fix build issue | The build fails with this error: [paste error]. Fix it and verify the build succeeds. Address the root cause, don't suppress the error.|
| Fix runtime issue | Use subagents to investigate why [service] is throwing [error]. Check logs and recent changes. |
| Code review | Read ... folder, What are the key files and flows?| 
| Build new feature | I want to build [brief description]. Interview me about edge cases, tradeoffs, and implementation using AskUserQuestion. Then write a spec to SPEC.md |
| Review PR (collaborate on PR) | Review the PR at [link]. Look for edge cases, race conditions, and consistency with existing patterns |
| Address PR feedback | Read the review comments on PR #[number]. Address each one, reply to the threads, and push fixes.|

### Commands

| commands | Role |
| --- | --- |
| /init | analyze a repo and create CLAUDE.md |
| /clear | At ~40% context usage, expect small inconsistencies. At ~70%, expect bigger mistakes. Use /clear between unrelated tasks |
| /models | Select a model |


### Running with Local LLM

* Create a file named Modelfile
    ```sh
    echo "FROM gemma4:26b
    PARAMETER num_ctx 65536" > Modelfile
    ```
* Create the optimized version
    ```sh
    ollama create gemma4-coding -f Modelfile
    ```
* Start claude:
    ```sh
    ANTHROPIC_BASE_URL="http://localhost:11434/v1" ANTHROPIC_API_KEY="local" claude --model gemma4-coding
    ```

This will be slow and will have some challenge with the plan model of Claude and gemma4.

### Sources

* [Deeplearning training](https://learn.deeplearning.ai/courses/claude-code-a-highly-agentic-coding-assistant)
* [Using Claude for a lot of things]()
* [Use LiteLLM as proxy for Claude code - tutorial](https://docs.litellm.ai/docs/tutorials/claude_responses_api)
* [Get the shit done: meta-prompting, context engineering and spec-driven development system for Claude Code](https://github.com/gsd-build/get-shit-done)

---

## Pi.dev

[Pi.dev](https://pi.dev/) is a minimalist terminal AI agent harness that exposes what it is doing so users can improve prompts and tool executions. By default, it provides an agent with four simple tools (read, write, edit, and bash), allowing you to layer on extensions, skills, and model controls to fit your exact workflow.

### Philosophy

* [How it works](https://docs.pi.dev/latest/how-pi-works)
* Pi relies heavily on structured context files to prevent prompt drift and save token usage. Pi walks up directory paths and concatenates all AGENTS.md files found at startup:
    * `~/.pi/agent/AGENTS.md`: global preferences
    * `./AGENTS.md`: project-specific rules
* Place a SYSTEM.md file (system prompt tuning) in your directory to append to or replace Pi's base prompt when you need specialized persona framing.
* Pi treats session history as a branching tree rather than a linear stack. Use `/tree` to visualize conversational decision branches. Branch off experiments using `/fork` or `/clone` without polluting or losing context from alternative solutions.
* Pi automatically compacts older context.
* Extensions are installed with `pi install npm: `. A common extension is `pi-web-access`, which adds live web searching and scraping capabilities.

### Commands

* [Slash command.](https://docs.pi.dev/latest/slash-commands)

| Shortcut / Command | Action|
| ---- | ---- |
| @filename | Fuzzy-find local files to attach directly to the prompt.|
| ! command | Execute a shell command directly in-line and send stdout to the agent. |
| !! command | Execute a shell command locally without feeding the output to the model context. |
| Ctrl + L / /model | Open the interactive model picker to switch providers mid-session. |
| Ctrl + P | Instantly cycle through your scoped default models. |
| Shift + Tab | Cycle reasoning/thinking budgets (off, low, medium, high, max). |
| pi -c / pi -r |Instantly continue the latest session (-c) or browse history for resume (-r).|


### Skills


* Skills can be added under `.pi/skills`. As an example, an agno-agent-builder skill has been added. Start the Pi harness with the path of the skill:

```sh
# In Pi settings or TUI
pi --skill .pi/skills/agno-agent-builder
# Non-interactive single-turn stdout output ideal for piping into Unix chains
pi -p "a query like a chat input message"
# Emits structured streaming JSON events for external tool consumers
pi -p "a query" --mode json
```

Then, within a session:

```sh
/skill:agno-agent-builder 
```

### How to

* [Quickstart with install](https://docs.pi.dev/latest/quickstart). 
* Update : `pi update`
* Always start from the folder you want as 'workspace'

???+ info "Using local agent"
    You can configure the Pi Coding Agent to use a local LLM with an OpenAI-compatible API by defining the local endpoint in your `~/.pi/agent/models.json` configuration.

    ```yaml
    "providers": {
        "m5-omlx": {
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

???+ question "How to add MCP server?"
    * [Product documentation](https://docs.pi.dev/latest/mcp).
    * List current servers: `pi mcp list`
    * Local stdio server: 
        ```sh
        pi mcp add filesystem -- npx -y @modelcontextprotocol/server-filesystem .
        ```
    * Remote HTTP server:
        ```sh
        pi mcp add agno-docs --url https://mcp.agno.com
        ```
    * In `~/.pi/agent/mcp.json`
    * Project-level scope. Add the --local (or -l) flag


---



