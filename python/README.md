# Python 3.14+ Environment

Virtual environment for python code located under `code/<subject>/`.

## Setup

```sh
cd python
uv venv .venv --python 3.14
source .venv/bin/activate
# update common dependencies
uv sync 
uv sync --extra pytorch        # required for PyTorch notebooks (classification, computer-vision, deep-learning)
uv sync --extra deep-learning   # optional: TF/Keras notebooks
uv sync --extra spark           # optional: Spark scripts
```

## Examples of executions

* Run one of the agno code
```sh
# under python
uv sync --extra agents
cd code
uv run python agents/agno_sdk/quickstart/first_mlx_agent_with_tool.py 
```


## Common errors

* "ImportError: attempted relative import with no known parent package": try running as a module (from code/ or agents/):
    ```sh
    uv run python -m agents.agno_sdk.quickstart.first_mlx_agent_with_tool
    uv run python -m agno_sdk.quickstart.first_mlx_agent_with_tool
    # OR
    uv run python agents/agno_sdk/quickstart/first_mlx_agent_with_tool.py
    ```

    Code needs to have
    ```python
    from ..config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY
    except ImportError:
        # Run as a bare script (e.g. uv run python agents/agno_sdk/quickstart/first_mlx_agent_with_tool.py):
        # __package__ is None, so fall back to an absolute import via the agents/ dir.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from agno_sdk.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_LLM_API_KEY
    ```


