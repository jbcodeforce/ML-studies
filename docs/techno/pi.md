# Pi Harness

[Pi.dev](https://pi.dev/) is a minimalist terminal AI agent harness that exposes what it is doing so users can improve prompts and tool executions. By default, it provides an agent with four simple tools (read, write, edit, and bash), allowing you to layer on extensions, skills, and model controls to fit your exact workflow.

## Philosophy

* [How it works](https://docs.pi.dev/latest/how-pi-works)
* Pi relies heavily on structured context files to prevent prompt drift and save token usage. Pi walks up directory paths and concatenates all AGENTS.md files found at startup:
    * `~/.pi/agent/AGENTS.md`: global preferences
    * `./AGENTS.md`: project-specific rules
* Place a SYSTEM.md file (system prompt tuning) in your directory to append to or replace Pi's base prompt when you need specialized persona framing.
* Pi treats session history as a branching tree rather than a linear stack. Use `/tree` to visualize conversational decision branches. Branch off experiments using `/fork` or `/clone` without polluting or losing context from alternative solutions.
* Pi automatically compacts older context.
* Extensions are installed with `pi install npm: `. A common extension is `pi-web-access`, which adds live web searching and scraping capabilities.

## Commands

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


## Skills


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

## How to

* [Quickstart wy
ith install](https://docs.pi.dev/latest/quickstart). 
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




