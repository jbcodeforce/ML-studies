# AGENTS.md

Personal ML / LLM study repository: runnable code and notebooks under `code/`, a MkDocs book under `docs/`, and standalone demos. Most subject folders have a `README.md` with exact run commands — prefer it over this file when they disagree.

## Repository map

| Path | What it is |
| --- | --- |
| `code/` | All subject code and notebooks, one folder per subject (see table below). Canonical subject → folder → docs → environment mapping: `code/SUBJECTS.md`. |
| `docs/` | MkDocs book source (Material theme). Navigation is defined in `mkdocs.yml`; new pages must be added there. Sections: `ml/`, `concepts/`, `genAI/`, `coding/`, `techno/`, `architecture/`, `data/`, `methodology/`, `neuro-symbolic/`. |
| `data/` | Shared datasets (iris, votes, movies, mammograms, …). Prefer reading from here instead of copying data into subject folders. |
| `jupyter/` | Jupyter kernel environment for notebooks under `code/<subject>/` (kernel name: `ml-studies-jupyter`). |
| `e2e-demos/` | Self-contained end-to-end demos (Streamlit/CLI apps), each with its own dependencies and README. Not part of `code/`'s `uv` project. |
| `assistants/km-agent/` | Knowledge-graph assistant stack (backend, agent team, chat UI) managed from a separate `km-agent` clone. Own README, own `.env` (from `example.env`), macOS `container` CLI. Do not run it from `code/.venv`. |
| `techno/` | Technology experiments not tied to a ML subject: `claude/`, `crew-ai/`, `gradio/`, `streamlit/`, `taipy/`. Some have their own `pyproject.toml`. |
| `scripts/` | Repo maintenance tools (see `scripts/README.md`). |
| `.agents/` | Agent-skill configuration: `issue-tracker.md`, `triage-labels.md`, `domain.md`. |
| `DOMAIN_MAP.md` | Multi-context domain model: one `GLOSSARY.md` per subject context. |
| `notebooks/` | Loose, unstructured files — not an active subject area; new work goes under `code/<subject>/`. |
| `mkdocs.yml`, `requirements.txt` | Book build configuration and dependencies (root-level, separate from `code/`'s `uv` project). |

## `code/` subjects

| Folder | Subject | Environment |
| --- | --- | --- |
| `perceptron/`, `logistic-regression/` | Classifiers | `code/.venv` |
| `classification/`, `regression/`, `unsupervised/`, `statistics/`, `nlp/` | Notebooks-heavy subjects | `jupyter/.venv` for notebooks |
| `computer-vision/`, `deep-learning/` | PyTorch / TF-Keras | `code/.venv --extra pytorch` / `--extra deep-learning` |
| `anomaly-detection/` | Outlier detection | `code/.venv --extra anomaly` |
| `time-series/` | ARIMA, exponential smoothing | `code/.venv` (own `pyproject.toml`, uv workspace member) |
| `LLM/` | LangChain, LlamaIndex, Ollama, HuggingFace, `shared/mlstudies/` | `code/.venv` — follow the folder README's sync command |
| `agents/` | Agno (`agno_sdk/`), LangGraph, LLM-wiki | `code/.venv --extra agents` |
| `shared/` | Shared utilities (plots, pandas, PyTorch helpers) | Either venv |
| `classical-ml/`, `tmp/` | Domain-modeling stub for the Classical ML glossary; runtime scratch (`agents.db`) — both ignored-ish, do not add code to `tmp/` | — |

`code/pyproject.toml` extras: `pytorch`, `deep-learning`, `anomaly`, `kaggle`, `agents`, `all`.

## Environments and commands

```sh
# Runnable .py scripts (most of code/)
cd code && uv sync [--extra <name>] && uv run python <path>

# Notebooks under code/<subject>/
cd jupyter && uv sync [--extra pytorch|deep-learning|spark]
uv run python -m ipykernel install --user --name ml-studies-jupyter
uv run python verify_notebooks.py [--all | <notebook>]

# Book (from repo root)
pip install -r requirements.txt && mkdocs serve     # http://127.0.0.1:8000
mkdocs gh-deploy                                    # publish to GitHub Pages
```

- Tests live beside the code (e.g. `code/agents/agno_sdk/**/tests/`, `code/perceptron/test_perceptron.py`) — run `uv run pytest <path>` from `code/`; subject READMEs give exact commands. (`code/pyproject.toml`'s `testpaths = ["tests"]` is stale: there is no `code/tests/`.)
- Local LLM servers (oMLX on `127.0.0.1:7999`, Ollama, Qdrant) are started per subject README, e.g. `code/agents/start_omlx.sh`. API keys live in `.env` files (gitignored, never commit them).

## Where to add new work

- New runnable script or notebook → `code/<subject>/` (use an existing subject; only create a new subject folder if it is a genuinely new topic, and add it to `code/SUBJECTS.md` and `DOMAIN_MAP.md`).
- New prose / concept explanation → `docs/<section>/`, then register it in `mkdocs.yml` `nav`.
- New dataset → `data/`; new standalone demo → `e2e-demos/<name>/` with its own README.
- New UI/tech experiment → `techno/<name>/`; shared code reused across subjects → `code/shared/` (or `code/LLM/shared/mlstudies/` for LLM/RAG factories).
- New domain vocabulary → the matching context's `GLOSSARY.md` (see `DOMAIN_MAP.md`), then run `domain.py lint`.
- Do not commit generated artefacts: `.venv/`, `tmp/`, `site/`, `*.pth`, `**/models/`, vector stores (`chroma_db/`, `qdrant_data/`, `agent_domain_store/`), `.env` files, or `.ipynb_checkpoints/` — all gitignored.

## Agent skills

### Issue tracker

Issues live in GitHub Issues (`gh` CLI). See `.agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `.agents/triage-labels.md`.

### Domain docs

Multi-context: see `DOMAIN_MAP.md` and `.agents/domain.md`.
