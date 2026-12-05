# Own knowledge code with local embedder and LLM server

07/2026. Based on agno different examples.

## Start Qdrant Vector Store using container

* Be sure container is started 
    ```sh
    container system start
    ```

* Start the vector store with local storage
    ```sh
    ./start_qdrant.sh
    ```
* See administration console at [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

`QDRANT_URL` defaults to `http://localhost:6333`. Both the LLM and the embedder are served by oMLX, as set in `.env` (see the [main README](../../README.md)):

```sh
EMBEDDER_MODEL=bge-small-en-v1.5-8bit   # required
EMBEDDER_BASE_URL=http://localhost:7999/v1
EMBEDDER_DIMENSIONS=384                 # vector size of the model, default 384
```

Hybrid search also needs a keyword (BM25) encoder: it runs locally with [FastEmbed](https://qdrant.github.io/fastembed/) and is downloaded on first use.

If you change the embedding model, delete the `astronomy` collection (dashboard or `qdrant_data/`) and set `processed` back to `false` in the manifest, as vectors from different models are not comparable.

## Prepare vector store

Documents are listed in [`test_docs/manifest.json`](./test_docs/manifest.json) (`local_file` or `github` sources, with metadata topics used for filtering). Each entry is inserted once; `processed` and `sha256` are written back to the manifest. To reload a document, set its `processed` to `false`.

Run from the `agents/` directory:

```sh
uv run python -m agno_sdk.knowledge.prepare_vs
```

A `github` entry uses `url` as `owner/repo` and `path` as the file in the repo; set `GITHUB_TOKEN` for private repos.

## Query the agent

The agent decides when to search the knowledge base (agentic RAG), streams its answer and shows each search as a `[tool: ...]` line. Sessions and traces are stored in `tmp/agents.db` (relative to where you run it) (see `agno_sdk/view_agent_db.py`).

```sh
uv run python -m agno_sdk.knowledge.omlx_adv_rag
```