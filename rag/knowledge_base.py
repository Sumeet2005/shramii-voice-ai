"""Knowledge-base document loading, section-aware chunking, and ChromaDB storage."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

SHRAMII_COLLECTION_NAME = "shramii_knowledge_base"
DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
MANAGED_DOCUMENT_FILES: dict[str, str] = {
    "faq.md": "faq",
    "price_list.md": "price_list",
}

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120


class KnowledgeBaseError(RuntimeError):
    """Base error for knowledge-base loading or ChromaDB operations."""


class KnowledgeBaseFileError(KnowledgeBaseError):
    """Raised when a required knowledge-base Markdown file is missing."""


class EmptyKnowledgeDocumentError(KnowledgeBaseError):
    """Raised when a knowledge-base Markdown file contains no usable text."""


class ChromaPersistenceError(KnowledgeBaseError):
    """Raised when ChromaDB storage or sync operations fail."""


class ChromaSettings(BaseSettings):
    """Environment-backed ChromaDB persistence configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    chroma_persist_directory: str = Field(
        default=".chroma",
        alias="CHROMA_PERSIST_DIRECTORY",
    )
    chroma_collection_name: str = Field(
        default=SHRAMII_COLLECTION_NAME,
        alias="CHROMA_COLLECTION_NAME",
    )


def get_chroma_settings() -> ChromaSettings:
    """Load ChromaDB settings from environment / `.env`."""
    return ChromaSettings()


def _slugify(value: str) -> str:
    """Create a deterministic ASCII-safe slug for chunk IDs."""
    ascii_part = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if ascii_part:
        return ascii_part[:48]
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _detect_chunk_language(text: str) -> str:
    """Classify chunk text as 'bilingual', 'hi', or 'en'."""
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]{3,}", text))
    if has_devanagari and has_latin:
        return "bilingual"
    if has_devanagari:
        return "hi"
    return "en"


def compute_document_version(content: str) -> str:
    """Return a deterministic short SHA-256 content hash for versioning."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def split_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split a Markdown document into `(section_title, section_body)` tuples by `## `."""
    lines = markdown_text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_title, tail))
    return sections


def load_and_split_document(
    file_path: Path,
    *,
    document_type: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], str]:
    """Load a Markdown knowledge file and split into metadata-rich deterministic chunks."""
    if not file_path.exists() or not file_path.is_file():
        raise KnowledgeBaseFileError(f"Knowledge-base document not found: '{file_path}'.")

    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise EmptyKnowledgeDocumentError(
            f"Knowledge-base document is empty: '{file_path.name}'."
        )

    doc_version = compute_document_version(raw_text)
    sections = split_markdown_sections(raw_text)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks: list[Document] = []
    seen_slug_counts: dict[str, int] = {}

    for section_title, section_body in sections:
        # Skip pure horizontal-rule or trivial divider fragments.
        stripped = section_body.replace("---", "").strip()
        if not stripped:
            continue

        base_slug = _slugify(section_title)
        seen_slug_counts[base_slug] = seen_slug_counts.get(base_slug, 0) + 1
        slug = (
            base_slug
            if seen_slug_counts[base_slug] == 1
            else f"{base_slug}_{seen_slug_counts[base_slug]}"
        )

        sub_texts = (
            [section_body]
            if len(section_body) <= chunk_size
            else splitter.split_text(section_body)
        )
        for idx, sub_text in enumerate(sub_texts):
            # Remove standalone Markdown horizontal rules before checking content.
            cleaned_lines = [
                line for line in sub_text.splitlines() if line.strip() != "---"
            ]
            content = "\n".join(cleaned_lines).strip()
            if not content:
                continue
            # Ensure section context stays attached on continuation chunks.
            if idx > 0 and not content.startswith("## "):
                content = f"## {section_title}\n\n{content}"

            chunk_id = f"{document_type}::{slug}::{idx}"
            chunks.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_file": file_path.name,
                        "document_type": document_type,
                        "section": section_title,
                        "language": _detect_chunk_language(content),
                        "chunk_id": chunk_id,
                        "document_version": doc_version,
                    },
                )
            )

    if not chunks:
        raise EmptyKnowledgeDocumentError(
            f"No non-empty chunks produced from '{file_path.name}'."
        )
    return chunks, doc_version


def load_all_knowledge_documents(
    documents_dir: Path | str | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], dict[str, str]]:
    """Load and chunk all managed FAQ and price-list Markdown files."""
    base_dir = Path(documents_dir) if documents_dir is not None else DEFAULT_DOCUMENTS_DIR
    all_chunks: list[Document] = []
    versions: dict[str, str] = {}

    for filename, doc_type in MANAGED_DOCUMENT_FILES.items():
        file_path = base_dir / filename
        chunks, doc_version = load_and_split_document(
            file_path,
            document_type=doc_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)
        versions[filename] = doc_version

    return all_chunks, versions


def get_vector_store(
    *,
    embeddings: Embeddings,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Open or create the persistent cosine-space ChromaDB collection."""
    settings = get_chroma_settings()
    resolved_dir = str(
        Path(persist_directory or settings.chroma_persist_directory).resolve()
    )
    resolved_collection = collection_name or settings.chroma_collection_name

    try:
        Path(resolved_dir).mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=resolved_collection,
            embedding_function=embeddings,
            persist_directory=resolved_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        logger.error("Failed to open ChromaDB vector store: %s", type(exc).__name__)
        raise ChromaPersistenceError(
            f"Failed to initialize ChromaDB collection '{resolved_collection}' "
            f"({type(exc).__name__})."
        ) from exc


def sync_documents_to_chroma(
    documents: list[Document],
    vector_store: Chroma,
) -> dict[str, Any]:
    """Idempotently upsert managed chunks and remove stale chunks from the same files.

    Never deletes documents belonging to other source files or other Chroma collections.
    """
    if not documents:
        raise EmptyKnowledgeDocumentError("Cannot ingest an empty document list.")

    try:
        new_ids = [str(doc.metadata["chunk_id"]) for doc in documents]
        new_id_set = set(new_ids)
        managed_sources = sorted({str(doc.metadata["source_file"]) for doc in documents})

        # Remove stale chunk IDs from managed source files that no longer exist.
        stale_ids: list[str] = []
        for source_file in managed_sources:
            existing = vector_store.get(where={"source_file": source_file})
            existing_ids = existing.get("ids") or []
            for old_id in existing_ids:
                if old_id not in new_id_set:
                    stale_ids.append(old_id)

        if stale_ids:
            vector_store.delete(ids=stale_ids)

        # Upsert all current documents with deterministic IDs.
        vector_store.add_documents(documents=documents, ids=new_ids)

        total_count = int(vector_store._collection.count())
        return {
            "chunks_upserted": len(new_ids),
            "stale_chunks_removed": len(stale_ids),
            "total_collection_documents": total_count,
        }
    except KnowledgeBaseError:
        raise
    except Exception as exc:
        logger.error("ChromaDB sync failed: %s", type(exc).__name__)
        raise ChromaPersistenceError(
            f"Failed to sync knowledge base to ChromaDB ({type(exc).__name__})."
        ) from exc
