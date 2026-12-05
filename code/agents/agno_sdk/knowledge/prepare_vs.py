"""
Prepare the knowledge base (Qdrant vector store) used by the RAG agent in omlx_adv_rag.py.

Start Qdrant first (see start_qdrant.sh), then run from the agents/ directory:

    uv run python -m agno_sdk.knowledge.prepare_vs

Documents to load are listed in test_docs/manifest.json. Each entry is inserted once:
`processed` and `sha256` are written back to the manifest after the insert.

Embeddings come from the oMLX server (OpenAI-compatible /embeddings), as set in .env.

Environment variables:
* EMBEDDER_MODEL (required), EMBEDDER_BASE_URL: the oMLX embedding model, e.g. bge-small-en-v1.5-8bit
* EMBEDDER_DIMENSIONS: vector size of that model, default 384 (bge-small)
* QDRANT_URL: default http://localhost:6333
* GITHUB_TOKEN: only for manifest entries with src_type "github"
"""

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.remote_content import GitHubConfig
from agno.vectordb.qdrant import Qdrant
from agno.vectordb.search import SearchType
from pydantic import BaseModel

from ..config import DEFAULT_LLM_API_KEY, EMBEDDER_BASE_URL, EMBEDDER_MODEL

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBEDDER_DIMENSIONS = int(os.getenv("EMBEDDER_DIMENSIONS", "384"))
COLLECTION_NAME = "astronomy"
DOCS_DIR = Path(__file__).resolve().parent / "test_docs"
MANIFEST_FILE = DOCS_DIR / "manifest.json"


class DocumentMetadata(BaseModel):
    name: str
    path: str
    url: str | None = None
    src_type: str
    sha256: str | None = None
    processed: bool
    updated_at: str | None = None
    metadata: dict


github_config = GitHubConfig(
    id="dynamic-repo",
    name="Dynamic GitHub Source",
    token=os.getenv("GITHUB_TOKEN"),
    branch="main",
)


def prepare_knowledge_base() -> Knowledge:
    """
    Connect to the Qdrant collection, with the oMLX embedder and hybrid (dense + keyword) search.
    """
    if not EMBEDDER_MODEL:
        raise RuntimeError("EMBEDDER_MODEL is not set: add it to the .env file (see ML_ENV_FILE)")
    embedder = OpenAIEmbedder(
        id=EMBEDDER_MODEL,
        base_url=EMBEDDER_BASE_URL,
        api_key=DEFAULT_LLM_API_KEY,
        dimensions=EMBEDDER_DIMENSIONS,
    )
    vector_db = Qdrant(
        collection=COLLECTION_NAME,
        url=QDRANT_URL,
        search_type=SearchType.hybrid,
        embedder=embedder,
    )
    try:
        vector_db.client.get_collections()
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant is not reachable at {QDRANT_URL}: {exc}. Start it with knowledge/start_qdrant.sh"
        ) from exc
    return Knowledge(vector_db=vector_db, content_sources=[github_config])


def load_documents_from_manifest(manifest_file: Path) -> list[DocumentMetadata]:
    """
    Load document metadata from a manifest file.
    """
    with open(manifest_file, "r") as f:
        return [DocumentMetadata.model_validate(item) for item in json.load(f)]


def save_manifest(manifest_file: Path, manifest: list[DocumentMetadata]) -> None:
    with open(manifest_file, "w") as f:
        json.dump([document.model_dump() for document in manifest], f, indent=4)
        f.write("\n")


def mark_processed(document: DocumentMetadata, content: str | None) -> None:
    """
    Record that the document is in the vector store, with the hash of the inserted content
    when it is known locally (not for remote sources).
    """
    document.processed = True
    document.updated_at = datetime.now().isoformat()
    document.sha256 = hashlib.sha256(content.encode()).hexdigest() if content is not None else None


def process_manifest(kb: Knowledge, manifest_file: Path = MANIFEST_FILE) -> None:
    """
    Insert the documents of the manifest that are not processed yet.
    """
    print(f"Process manifest file: {manifest_file}")
    manifest = load_documents_from_manifest(manifest_file)
    for document in manifest:
        if document.processed:
            continue
        print(f"Process document: {document.name} ({document.src_type}) with metadata: {document.metadata}")
        if document.src_type == "local_file":
            path = DOCS_DIR / document.path
            kb.insert(name=document.name, path=str(path), metadata=document.metadata)
            content = path.read_text()
        elif document.src_type == "github":
            # file() only builds a reference (document.url is "owner/repo"); agno fetches the text on insert
            remote_content = github_config.file(document.path, repo=document.url)
            kb.insert(name=document.name, remote_content=remote_content, metadata=document.metadata)
            content = None
        else:
            print(f"Unknown src_type {document.src_type!r} for {document.name}, skipped")
            continue
        # kb.insert only logs fetch/embedding errors (e.g. GitHub 401), so check the document is stored
        if not kb.vector_db.name_exists(document.name):
            print(f"Document {document.name} was not stored in the vector store, left unprocessed")
            continue
        mark_processed(document, content)
        # save after each insert so a failure later does not re-insert what is already stored
        save_manifest(manifest_file, manifest)


if __name__ == "__main__":
    process_manifest(prepare_knowledge_base())
    # kb.vector_db.delete_by_name("Introduction") to remove a document from the store
