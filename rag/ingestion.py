"""Idempotent CLI ingestion pipeline for the Shramii Voice AI knowledge base.

Usage:
    python -m rag.ingestion
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langsmith import traceable

from rag.embeddings import get_embedding_settings, get_embeddings
from rag.knowledge_base import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    SHRAMII_COLLECTION_NAME,
    get_chroma_settings,
    get_vector_store,
    load_all_knowledge_documents,
    sync_documents_to_chroma,
)
from rag.schemas import IngestionSummary


@traceable(name="rag_ingest_knowledge_base", run_type="chain")
def ingest_knowledge_base(
    *,
    documents_dir: Path | str | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
    embeddings: Embeddings | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IngestionSummary:
    """Load, chunk, embed, and idempotently sync FAQ and price-list documents to ChromaDB."""
    documents, versions = load_all_knowledge_documents(
        documents_dir=documents_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    emb_settings = get_embedding_settings()
    chroma_settings = get_chroma_settings()

    active_embeddings = embeddings if embeddings is not None else get_embeddings()
    resolved_dir = str(
        Path(persist_directory or chroma_settings.chroma_persist_directory).resolve()
    )
    resolved_collection = collection_name or SHRAMII_COLLECTION_NAME

    vector_store = get_vector_store(
        embeddings=active_embeddings,
        persist_directory=resolved_dir,
        collection_name=resolved_collection,
    )
    sync_stats = sync_documents_to_chroma(documents, vector_store)

    model_label = (
        emb_settings.embedding_model_name
        if embeddings is None
        else type(active_embeddings).__name__
    )

    return IngestionSummary(
        collection_name=resolved_collection,
        persist_directory=resolved_dir,
        embedding_model=model_label,
        files_processed=sorted(versions.keys()),
        chunks_upserted=sync_stats["chunks_upserted"],
        stale_chunks_removed=sync_stats["stale_chunks_removed"],
        total_collection_documents=sync_stats["total_collection_documents"],
        document_versions=versions,
    )


def format_ingestion_summary(summary: IngestionSummary) -> str:
    """Format a clean human-readable ingestion summary report."""
    lines = [
        "=== Shramii Voice AI — RAG Knowledge Base Ingestion Report ===",
        f"  Collection       : {summary.collection_name}",
        f"  Persist Directory: {summary.persist_directory}",
        f"  Embedding Model  : {summary.embedding_model}",
        f"  Files Processed  : {', '.join(summary.files_processed)}",
        f"  Chunks Upserted  : {summary.chunks_upserted}",
        f"  Stale Removed    : {summary.stale_chunks_removed}",
        f"  Total Documents  : {summary.total_collection_documents}",
        "  Versions         :",
    ]
    for filename, version in summary.document_versions.items():
        lines.append(f"    - {filename}: {version}")
    return "\n".join(lines)


def main() -> int:
    """CLI entrypoint for `python -m rag.ingestion`."""
    try:
        summary = ingest_knowledge_base()
        print(format_ingestion_summary(summary))
        return 0
    except Exception as exc:
        print(f"RAG ingestion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
